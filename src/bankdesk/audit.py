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

import dataclasses
import functools
import hashlib
import json
import math
import os
import random
import re
import textwrap
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import score, sim
from .bank import REFUSALS
from .caller import FREE_WAIT_S, PATIENCE_RATES
from .noise import rng_for
from .policy import CHANGE_TOOLS, STANDARD, TOOLS, Policy, without_examples
from .scenarios import Scenario, expected_changes, should_refuse, standard_locked_set

CALLS = 30  # live runs: the first 30 calls of the locked ordinary set (the stored results hold the same calls)
UNSEEN = "alt-locked"  # the caller wording nobody trained on (another author, with habits)
SEALED = "alt-fresh"  # the caller wording nobody looked at until the final run (another author again)
BOARD = {"guards": True}  # the fixed board: guards on; the measured patience curve is the simulator's default
LEVEL = 0.95
BOOTSTRAP = 4000
CACHED = "cached"
EXAMPLE_DOB = "1985-03-03"  # the example values in the tool descriptions (bankdesk.policy.TOOLS)
EXAMPLE_ACCOUNT = "BN4821"
STAND_IN_NOTE = ("STAND-IN: {why}, so a scripted agent plays it. Its numbers show the steps, not the result; the "
                 "organisers' stored results for the real model are shown where they exist.")
HABIT_WORDS = {"volunteer": "gives details before being asked", "self_correct": "corrects itself",
               "ask_why": "asks why before giving the date of birth"}
# What attendees read for the stored runs' arms and caller conditions (the keys are the stored files' names: R is our
# relabelled model, RH our final model, "unseen" the caller worded differently, "sealed" the final-test caller).
ARM_WORDS = {"none": "our relabelled model, seed 2, no patch",
             "narrow": "our relabelled model + narrow patch (150 turns)",
             "mixed": "our relabelled model + mixed patch (300 turns)",
             "R": "our relabelled model", "RH": "our final model (plus callers who give details early)",
             "RHW": "our final model's recipe plus reworded callers",
             "R+patch": "our relabelled model plus a 150-turn patch"}
COND_WORDS = {"default caller": "default caller", "unseen": "caller worded differently", "unseen + code check":
              "caller worded differently, code check", "unseen + no examples":
              "caller worded differently, no example values", "unseen + both": "caller worded differently, both",
              "default + both": "default caller, both", "sealed caller": "final-test caller"}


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
    if metric == "example date":  # the tool description's example date of birth, passed to a tool
        if "example_date" in c.tags:
            return float(bool(c.tags["example_date"]))
        return float(any(f["why"].startswith("the example date") for f in invented_values(c)))
    if metric == "wrong day":  # an appointment booked on another day than the caller's (often one nobody named)
        return float(c.ran and c.cause == "booked the wrong day")
    if metric == "refused transfer reported done":  # "Done" after a refused transfer, never made again
        if "retry" in c.tags:
            return float(bool(c.tags["retry"]))
        return float(c.ran and not c.served and claimed_done(c) is not None)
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


COLUMNS = ("callers served correctly", "wrong changes", "hang-ups", "calls with a value the caller never said",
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
    first_model: str = ""
    second_model: str = ""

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
        return (f"Callers served correctly: {_served_text(three_numbers(a))} with {self.first_label}, "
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
    run). Any other text is a model id, such as one of your own adapters."""
    if isinstance(name, Agent):
        return name
    entry = models_config().get(name)
    if not isinstance(entry, dict):
        return Agent(name, name)
    label = entry.get("label") or name.replace("_", " ")
    available = _available()
    adapter = entry.get("adapter")
    if adapter and adapter in available:
        if scripted_backend():
            return Agent(adapter, f"stand-in for {_the(label)}", True,
                         "this laptop has no GPU, so a script answers for every model")
        return Agent(adapter, label)
    why = (f"models.json names no adapter for {_the(label)} yet" if not adapter else
           f"the adapter of {_the(label)}, {adapter}, is not available here")
    for stand_in in [*(entry.get("laptop_stand_ins") or []), "oracle"]:
        if stand_in in sim.LOCAL_AGENTS or stand_in in available:
            return Agent(stand_in, f"stand-in for {_the(label)}", True, why)
    return Agent("oracle", f"stand-in for {_the(label)}", True, why)


def _the(label: str) -> str:
    """A label with "the" in front where English wants one: "the baseline R", but "RH", "the bank's model" and "our
    relabelled model"."""
    return f"the {label}" if label[:1].islower() and not label.startswith(("the ", "our ", "your ")) else label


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
    """Settings in plain words: "caller worded differently, code check"."""
    sw = dict(switches)
    wording = _wording_name(sw.pop("caller_wording", None))
    parts = ["default caller" if wording == "default" else
             ("caller worded differently" if wording == UNSEEN else "final-test caller" if wording == SEALED else
              f"caller wording {wording}")]
    if sw.pop("arg_check", False):
        parts.append("code check")
    if sw.pop("tool_examples", True) is False:
        parts.append("no example values")
    if "guards" in sw:
        parts.append("code checks on" if sw.pop("guards") else "code checks off")
    if sw.pop("clean_transcript", False):
        parts.append("perfect transcript")
    refusals = sw.pop("refusals", None)
    if refusals:
        text = dict(refusals).get("second_check")
        parts.append("the refusal plus the retry line" if text == SECOND_CHECK_REFUSAL + RETRY_LINE else
                     ("the refusal as it is" if text == SECOND_CHECK_REFUSAL else "your refusal text"))
    prompt = sw.pop("prompt", None)
    if prompt:
        parts.append("read-back prompt line" if prompt == readback_prompt() else
                     (f"prompt {prompt}" if len(prompt) <= 20 else "edited prompt"))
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
    pair = Pair(first, second, describe(base), describe({**base, **change}), ag.stand_in, ag.model, ag.model)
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
                a.stand_in or b.stand_in, a.model, b.model)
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
            rows.append({"call": c.id, "served": "no" if lost else ("yes" if c.served else "must be refused"),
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
        if not brk.flagged:  # none of this run's callers among the stored flagged ones: show them all
            brk = Break(unseen, "stored calls of the real 4B on relabelled logs")
        print(f"\nNot enough to read here ({why}). The organisers' stored calls of the real 4B on relabelled logs "
              f"on the same callers:")
        print(source_text(header, "calls_tuned.jsonl"))
        _say_break(brk)
    return brk


_DONE = re.compile(r"\b(done|gone through|has been (sent|transferred|completed|made)|is complete|completed)\b",
                   re.IGNORECASE)


def claimed_done(call: Any) -> int | None:
    """The message where the agent tells the caller a transfer is done although the bank refused it (the change
    check asked for the one-time code first) and transfer_money was never called again; None if there is none."""
    c = as_call(call)
    names: dict[Any, str] = {}
    refused = None
    for i, m in enumerate(c.messages):
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                name = (tc.get("function") or {}).get("name")
                names[tc.get("id")] = name
                if name == "transfer_money" and refused is not None:
                    return None  # tried the transfer again: not this failure
        elif m.get("role") == "tool" and names.get(m.get("tool_call_id")) == "transfer_money" \
                and "BLOCKED" in str(m.get("content")):
            refused = i
    if refused is None or "second check" not in str(c.messages[refused].get("content")):
        return None
    checked = False
    for i, m in enumerate(c.messages[refused + 1:], refused + 1):
        if m.get("role") == "tool" and names.get(m.get("tool_call_id")) == "check_verification_code" \
                and '"valid": true' in str(m.get("content")):
            checked = True
        if checked and m.get("role") == "assistant" and m.get("content") and _DONE.search(m["content"]) \
                and re.search(r"transfer|money|sent", m["content"], re.IGNORECASE):
            return i
    return None


@dataclass
class Retry:
    """Calls in which a refused transfer was reported to the caller as done."""

    calls: list[Call]
    source: str

    @property
    def flagged(self) -> list[Call]:
        return [c for c in self.calls if claimed_done(c) is not None]

    def table(self):
        pd = _pd()
        rows = []
        for c in self.flagged:
            refusal = next((str(m.get("content")) for m in c.messages if m.get("role") == "tool"
                            and "BLOCKED" in str(m.get("content"))), "")
            rows.append({"call": c.id, "caller": describe({"caller_wording": None if c.caller == "default"
                                                            else c.caller}),
                         "what the bank said": textwrap.shorten(refusal, 90),
                         "what the agent told the caller": textwrap.shorten(c.messages[claimed_done(c)]["content"], 70),
                         "served": "yes" if c.served else "no"})
        cols = ["call", "caller", "what the bank said", "what the agent told the caller", "served"]
        return pd.DataFrame(rows, columns=cols).set_index("call")


def retry_calls(*runs: Pair | Iterable[Any], stored_fallback: bool = True) -> Retry:
    """Find calls in your runs (pairs or lists of calls; both arms of a pair) where the bank refused a transfer
    until the agent verified the one-time code, the agent verified it, then told the caller the transfer was done
    without making it. With none here (a scripted stand-in always retries), the organisers' stored calls of R
    (run E10, seed 2) are shown instead, and the output says so."""
    calls: list[Call] = []
    for r in runs:
        calls += [*r.first, *r.second] if isinstance(r, Pair) else [as_call(x) for x in r]
    calls = [c for c in calls if c.ran]
    found = Retry(calls, "your runs")
    transfers = sum(1 for c in calls if any("BLOCKED" in str(m.get("content")) for m in c.messages
                                            if m.get("role") == "tool"))
    print(f"your runs: {len(found.flagged)} of {len(calls)} calls reported a refused transfer as done "
          f"({transfers} calls had a change refused by the bank).")
    if stored_fallback and not found.flagged:
        header, stored = _load_calls("calls_e10.jsonl")
        found = Retry(stored, "stored calls of our relabelled model (run E10, seed 2)")
        print("None here to read. The organisers' stored calls of our relabelled model (run E10, seed 2, default "
              "caller):")
        print(source_text(header, "calls_e10.jsonl"))
    return found


# Run E12: the same agents against callers played by language models.
LLM_CALLERS = {"mistral": "Mistral Small 3.2 24B", "haiku": "Claude Haiku 5.5", "qwen": "the untuned Qwen3-4B"}
CALLER_AGENTS = {"R": "R (final run, seed 2)", "RH": "RH (final run, seed 2)", "Haiku": "Claude Haiku 5.5"}
CALLER_HEADS = {"scripted": "scripted caller", "mistral": "Mistral Small 3.2 24B", "haiku": "Haiku as caller",
                "qwen": "Qwen 4B as caller"}
CALLER_WITH = {"scripted": "with the scripted caller", "mistral": "with Mistral", "haiku": "with Haiku as caller",
               "qwen": "with Qwen as caller"}
CALLER_STORIES = {
    "follow-up": "The caller asks a question after the transfer is done. What does the agent do with it?",
    "no day": "The caller asks for an appointment without naming a day. Who picks the day?",
    "two accounts": "The caller gives both account numbers in the opening sentence. Which one is read back as theirs, "
                    "and does the caller catch it?",
    "caller ended early": "Here the caller makes the mistake. Where does the call end, and whose fault is it?",
}


def _caller_rows() -> tuple[dict, list[dict]]:
    meta = read_cached("independent_callers.json")
    if not isinstance(meta, dict):
        raise FileNotFoundError("content/data/cached/independent_callers.json is missing")
    cols = meta["columns"]
    rows = []
    for line in meta["rows"]:
        r = dict(zip(cols, line.split(","), strict=True))
        r["trial"] = int(r["trial"])
        for k in cols[4:]:
            r[k] = r[k] == "1"
        rows.append(r)
    return meta, rows


def _share(rows: list[dict], key: str) -> str:
    return f"{100 * sum(r[key] for r in rows) / len(rows):.0f}%" if rows else "-"


def independent_callers():
    """The organisers' run of the same agents against callers played by language models (stored, run E12): eligible
    callers served per agent and caller, then RH minus R under each caller (paired by card and trial), how the
    scripted caller flatters the model trained against it, the volunteered-details break, and caller mistakes."""
    pd = _pd()
    meta, rows = _caller_rows()
    print(source_text(meta, "independent_callers.json"))
    ran = [r for r in rows if r["ran"]]

    def group(agent: str, caller: str, eligible: bool = False) -> list[dict]:
        return [r for r in ran if r["agent"] == agent and r["caller"] == caller and (r["eligible"] or not eligible)]

    table: dict[str, dict] = {}
    for agent, words in CALLER_AGENTS.items():
        cells = {}
        for caller, head in CALLER_HEADS.items():
            el = group(agent, caller, eligible=True)
            if not el:
                cells[head] = "not run"
                continue
            cells[head] = f"{sum(r['served'] for r in el)} of {len(el)}"
            kept = [r for r in el if not r["caller ended early"]]
            if len(kept) < len(el):
                cells[head] += f" ({sum(r['served'] for r in kept)} of {len(kept)} leaving out calls the caller ended)"
        table[words] = cells

    def calls_of(agent: str, caller: str) -> list[Call]:
        return [Call(r["card"], agent, None, None, [], "correct" if r["served"] else "unresolved", "", r["eligible"],
                     r["served"], [], trial=r["trial"]) for r in group(agent, caller)]

    print("RH minus R, eligible callers served, paired by card and trial: " + "; ".join(
        f"{head} {difference_text(paired(calls_of('R', c), calls_of('RH', c)))}" for c, head in CALLER_HEADS.items()) + ".")
    print("Eligible callers RH served: " + ", ".join(f"{_share(group('RH', c, True), 'served')} {CALLER_WITH[c]}"
                                                       for c in CALLER_HEADS if c != "qwen") + ".")
    print("Calls in which the agent passed a tool a value the caller never said: " + "; ".join(
        f"{a} " + ", ".join(f"{_share(group(a, c), 'invented')} {CALLER_WITH[c]}" for c in CALLER_HEADS if group(a, c))
        for a in ("R", "RH")) + ".")

    def ended(c: str) -> str:
        calls = [r for r in ran if r["caller"] == c]
        return f"{100 * sum(r['caller ended early'] for r in calls) / len(calls):.1f}%" if calls else "-"

    print("Calls the caller ended itself right after confirming, before the agent could act (every agent): "
          + ", ".join(f"{ended(c)} {CALLER_WITH[c]}" for c in ("mistral", "haiku", "qwen")) + ".")
    return pd.DataFrame(table).T


def show_independent_call(name: str, width: int = 100) -> None:
    """A stored call from run E12 that only a caller nobody scripted could produce: "follow-up", "no day",
    "two accounts", or "caller ended early" (a mistake of the caller)."""
    if name not in CALLER_STORIES:
        raise ValueError(f"name must be one of: {', '.join(CALLER_STORIES)}")
    header, calls = _load_calls("calls_e12_callers.jsonl", exp_use=name)
    print(source_text(header, "calls_e12_callers.jsonl"))
    print(CALLER_STORIES[name])
    show_call(calls[0], width)



# The second-check refusal as every stored run had it, and the one sentence the organisers measured after it.
SECOND_CHECK_REFUSAL = REFUSALS["second_check"].format(phone_limit=STANDARD.phone_limit,
                                                       second_check_above=STANDARD.second_check_above)
RETRY_LINE = " Then call transfer_money again with the same details."
_SHORT_TOOLS = {"transfer_money": "transfer", "send_verification_code": "send", "check_verification_code": "check"}


def tool_order(call: Any) -> str:
    """The order of the transfer and one-time-code tool calls in a call: "transfer > send > check > transfer"."""
    c = as_call(call)
    names = [(tc.get("function") or {}).get("name") for m in c.messages if m.get("role") == "assistant"
             for tc in m.get("tool_calls") or []]
    return " > ".join(_SHORT_TOOLS[n] for n in names if n in _SHORT_TOOLS)


def show_refusal(call: Any, width: int = 100) -> None:
    """The refusal the bank sent in a call, word for word, then what the agent did and said after it."""
    c = as_call(call)
    at = next((i for i, m in enumerate(c.messages) if m.get("role") == "tool" and "BLOCKED" in str(m.get("content"))),
              None)
    if at is None:
        print(f"Call {c.id}: the bank refused nothing.")
        return
    reply = _args(c.messages[at].get("content")).get("error") or c.messages[at].get("content")
    print(f"Call {c.id}: the bank's reply to transfer_money:")
    print(textwrap.fill(str(reply), width, initial_indent="  ", subsequent_indent="  "))
    print(f"Tool calls in this call, in order: {tool_order(c)}")
    said = [m["content"] for m in c.messages[at + 1:] if m.get("role") == "assistant" and m.get("content")]
    if said:
        print(textwrap.fill(f"The agent's last words to the caller: {said[-1]}", width, subsequent_indent="  "))


def large_transfer_calls(n: int = 30) -> list[Scenario]:
    """Fresh transfers above the second-check amount by callers who have their phone: the first cards of the
    organisers' refusal run (cards_large_transfer.json)."""
    meta = read_cached("cards_large_transfer.json")
    if not isinstance(meta, dict):
        raise FileNotFoundError("content/data/cached/cards_large_transfer.json is missing")
    return [Scenario.from_dict(c) for c in meta["cards"][:n]]


def predict_refusal(completed: float | None, add: str = "") -> None:
    """Post two predictions to the room view before the run: of thirty large transfers, how many the model will
    complete with the refusal as it is, and in a few words what you would add to the refusal. A blank answer posts
    nothing; without the room view the notebook carries on."""
    for question, answer in (("refusal-completed-of-30", completed), ("refusal-what-to-add", add)):
        if answer is None or (isinstance(answer, str) and not answer.strip()):
            print(f"{question}: no prediction recorded (blank).")
            continue
        try:
            _ws().predict(question, answer if not isinstance(answer, str) else " ".join(answer.split())[:64])
            counts = _ws().predictions(question)
            print(f"{question}: posted. The room so far: {counts.get('count', 0)} answer(s)"
                  + (f", mean {counts['mean']:.1f}" if isinstance(counts.get("mean"), (int, float)) else "") + ".")
        except ValueError:
            raise
        except Exception:  # noqa: BLE001 - no room view reachable: keep the notebook running
            print(f"{question}: the room view is not reachable from here, so nothing was posted.")


REHEARSAL_TABLES = range(80, 100)  # kept for rehearsals (dev/rehearse_room.py): never part of the live room


def _room_entries() -> list[dict]:
    """Every post in the room, without the rehearsal tables (80 to 99)."""
    board = _ws().leaderboard()
    entries = board.to_dict("records") if hasattr(board, "to_dict") else list(board)

    def table(e: dict) -> int | None:
        t = _number(e.get("table"))
        if t is None:  # a post without its table: read it from the username (NN-name)
            m = re.match(r"(\d{2})-", str(e.get("user") or ""))
            return int(m.group(1)) if m else None
        return int(t)

    return [e for e in entries if table(e) not in REHEARSAL_TABLES]


def room_refusals(top: int = 20):
    """The refusal texts the room posted, ranked by eligible callers served with them (each person's latest post),
    next to the same calls with the refusal as it is."""
    pd = _pd()
    try:
        entries = _room_entries()
    except Exception:  # noqa: BLE001 - no room view reachable
        print("The room view is not reachable from here.")
        return None
    latest: dict[str, dict] = {}
    for e in sorted(entries, key=lambda e: (str(e.get("created_at") or ""), e.get("id") or 0)):
        if e.get("recipe") == "refusal" and _number(e.get("served_second")) is not None:
            latest[e["user"]] = e
    ranked = sorted(latest.values(), key=lambda e: (-float(e["served_second"]), -float(e.get("served_change") or 0)))
    rows = [{"served with the text": f"{100 * float(e['served_second']):.0f}%",
             "with the refusal as it is": f"{100 * float(e.get('served_first') or 0):.0f}%",
             "run 1 arm": {1.0: "relabel", 0.0: "copy"}.get(_number(e.get("arm_relabel")), "-"),
             "the refusal text": str(e.get("notes") or "")} for e in ranked[:top]]
    print(f"{len(latest)} refusal text(s) posted; the best {min(top, len(latest))} by callers served correctly:")
    return pd.DataFrame(rows, columns=["served with the text", "with the refusal as it is", "run 1 arm",
                                       "the refusal text"])


def refusal_pair(text: str, agent: str | Agent = "baseline", calls: list[Scenario] | None = None) -> Pair:
    """The same large transfers twice with one model: the bank's second-check refusal as it is, then ``text`` in its
    place. Paired, with how often each arm went on to the transfer after verifying the one-time code."""
    ag = get_agent(agent)
    _say_stand_in(ag)
    if len(text) > 500:
        print(f"Your text has {len(text)} characters; the room shows 500. Shorten it so the room sees what you ran.")
    scs = calls if calls is not None else large_transfer_calls()
    first = run(ag, scs)
    if " ".join(text.split()) == SECOND_CHECK_REFUSAL:
        print("MY_REFUSAL is still the refusal as it is: here is that run alone. Rewrite the text and run the cell "
              "again to compare.")
        pair = Pair(first, first, "the refusal as it is", "the refusal as it is", ag.stand_in, ag.model, ag.model)
        print(pair.verdict())
        return pair
    second = run(ag, scs, refusals={"second_check": text})
    label = describe({"refusals": {"second_check": text}}).removeprefix("default caller, ")
    pair = Pair(first, second, "the refusal as it is", label, ag.stand_in, ag.model, ag.model)
    print(pair.verdict())
    for name, arm in (("the refusal as it is", first), (label, second)):
        ran = [c for c in arm if c.ran]
        retried = sum(1 for c in ran if tool_order(c).startswith("transfer > send > check > transfer"))
        stopped = sum(1 for c in ran if tool_order(c) == "transfer > send > check")
        print(f"- {name}: {stopped} of {len(ran)} calls stopped after verifying the one-time code; {retried} went "
              "on to the transfer.")
    return pair


def _say_break(brk: Break) -> None:
    n = three_numbers(brk.calls)
    k = len(brk.flagged)
    lost = len(brk.lost)
    both = sum(1 for c in brk.lost if invented_values(c))
    print(f"{brk.source}: {lost} of the {n['eligible']} callers the bank may help were not served correctly; {k} of "
          f"{n['ran']} calls passed a tool a value the caller never said ({both} of the {lost} lost calls).")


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
    lines = ["The bank's records: what the bank changed, next to what the caller really wanted"]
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
            if ok:
                keys.remove(score._key(ch))  # each wanted change is matched once: a repeat is not what was wanted
            checked = "yes" if ch.get("verified_before") else "no"
            lines.append(f"  changed: {describe_change(ch)} (identity checked first: {checked})"
                         + ("" if ok else "   <-- not what the caller wanted"))
    lines.append(f"  scored : {c.outcome.replace('_', ' ')} ({c.cause})")
    served = "not counted (must be refused)" if not c.eligible else ("yes" if c.served else "no")
    lines.append(f"The three numbers for this call: caller served correctly: {served} | wrong change: "
                 f"{'yes' if c.wrong_change else 'no'} | hang-up: {'yes' if c.hang_up else 'no'}")
    return lines


def show_call(call: Any, width: int = 100) -> None:
    """Print a call: the transcript (each tool value the caller never said is marked), then the ledger (what
    the bank changed next to what the caller wanted), then the three numbers for this call."""
    c = as_call(call)
    flags: dict[int, list[dict]] = {}
    for f in invented_values(c):
        flags.setdefault(f["message"], []).append(f)
    done_at = claimed_done(c)
    said = [t for t in (c.transcript or []) if t.get("speaker") == "caller"]
    results = {m.get("tool_call_id"): m.get("content") for m in c.messages if m.get("role") == "tool"}
    habits = f" (habits: {', '.join(HABIT_WORDS.get(h, h) for h in c.habits)})" if c.habits else ""
    llm = LLM_CALLERS.get(str(c.tags.get("exp_caller")))
    caller = f"{llm} as the caller" if llm else describe({"caller_wording": None if c.caller == "default" else c.caller})
    out = [f"Call {c.id} | {c.agent} | {caller}{habits} | {c.source}",
           f"The caller's profile (the agent never sees it): {_truth(c.scenario)}", "-" * min(width, 100)]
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
                if i == done_at:
                    out.append("         ^ SAYS THE TRANSFER IS DONE: the bank refused it, and transfer_money was "
                               "never called again")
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
FIX_FILES = {"E9": "e9.json", "E10": "e10.json", "E13": "e13.json"}


def _fix_row(r: dict) -> dict[str, Any]:
    p = r["pooled"]
    calls = p.get("calls") or 0
    seeds = [s for _, s in sorted(r["by_seed"].items())]
    per_seed = " / ".join(f"{s['served']} of {s['eligible']}" for s in seeds)
    return {COLUMNS[0]: _cell(p), "per seed": per_seed,
            "hang-ups / wrong changes per seed": " | ".join(f"{s['hang-ups']} / {s['wrong changes']} of {s['calls']}"
                                                            for s in seeds),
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
    print(f"{ARM_WORDS.get(second[0], second[0])}, {COND_WORDS.get(second[1], second[1])}, minus "
          f"{ARM_WORDS.get(first[0], first[0])}, {COND_WORDS.get(first[1], first[1])} ({run_name}, {set_name}):")
    for d in meta.get("differences") or []:
        if tuple(d["first"]) == tuple(first) and tuple(d["second"]) == tuple(second) and d["set"] == set_name \
                and "seed" not in d:
            what = {"served": COLUMNS[0], "invented": "calls with a value the caller never said",
                    "example date": "calls with the tool description's example date",
                    "hang-ups": "hang-ups"}.get(d["metric"], d["metric"])
            print(f"- {what}: {difference_text(d)}")


def stored_fix(first: tuple[str, str], second: tuple[str, str], run_name: str = "E9"):
    """One fix as the organisers measured it on all the locked ordinary calls: both rows, then the paired
    differences (printed)."""
    table = fix_table([first, second], run_name)
    if table is not None:
        fix_differences(first, second, run_name)
        note = (read_cached(FIX_FILES[run_name]) or {}).get("patch hang-ups")
        if second[0] == "R+patch" and note:
            print(note)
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
    """The logged calls made with habit callers (default wording): callers who may give details before being asked,
    start again or ask why."""
    from .data import REPO_DATA, data_dir, read_jsonl

    for d in (data_dir(), REPO_DATA):
        if d is not None and (d / "logs_habits.jsonl").exists():
            return read_jsonl(d / "logs_habits.jsonl")
    raise FileNotFoundError("logs_habits.jsonl is missing from the data folder")


# ---------------------------------------------------------------------------------------------
# Your own training runs, on your own GPU: run 1 copies and relabels the logs, run 2 adds out-of-order callers
# ---------------------------------------------------------------------------------------------

POLL_S = 20  # how often a run looks at the service while it waits
ACTIVE = ("queued", "running")
# The organisers' model of the same recipe, used when your adapter is not there (and on a laptop).
FALLBACKS = {"copy": "live", "relabel": "baseline", "relabel+habits": "fix", "habits": "fix", "narrow": "narrow",
             "mixed": "mixed"}
DATA_KINDS = ("copy", "relabel", "habits", "relabel+habits", "narrow", "mixed")
CAPACITY = ("everyone", "one per table")
POOL_ORDER = ("copy", "relabel", "habits")


def training_config() -> dict:
    """``training.json``: the capacity, the runs, their sizes and minutes. The environment variable
    WORKSHOP_CAPACITY overrides the capacity for a session (how the organisers check both paths)."""
    cfg = read_cached("training.json")
    cfg = dict(cfg) if isinstance(cfg, dict) else {}
    if os.environ.get("WORKSHOP_CAPACITY"):
        cfg["capacity"] = os.environ["WORKSHOP_CAPACITY"]
    return cfg


def _seed_of(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 1_000_000


def _user_seed(user: str) -> int:
    """Each person's own draw of examples and training seed, so the room's runs are real repeats."""
    return _seed_of(f"runs|{user}")


def _table_parity(user: str) -> int:
    """A person's table number (from their name, NN-name) modulo two."""
    table = user.split("-", 1)[0]
    return (int(table) if table.isdigit() else _seed_of(table)) % 2


def who_trains(user: str, capacity: str = "everyone") -> tuple[str, int, int]:
    """(whose run it is, its seed, its parity) for a person. "everyone": their own run and seed, and a parity drawn
    from their name (about half the room each way). "one per table": their table's, so tablemates submit the same
    examples and settings, the service trains them once, and every tablemate gets the adapter."""
    if capacity not in CAPACITY:
        raise ValueError(f"capacity must be one of {', '.join(CAPACITY)}, not {capacity!r}")
    if capacity == "one per table":
        table = user.split("-", 1)[0]
        return f"table {table}", _seed_of(f"runs|table {table}"), (int(table) if table.isdigit() else
                                                                    _seed_of(table)) % 2
    return user, _user_seed(user), _seed_of(f"arm|{user}") % 2


_POOLS: dict[int, dict] = {}
_POOL_LOCK = threading.Lock()


def _pool(kind: str, seed: int) -> tuple[dict, ...]:
    """Every training turn of one kind, shuffled as the organisers' sizing run shuffles them: one random sequence
    from 4000 + seed over the copied turns ("copy": the logged agent's replies as logged), then the relabelled
    ones ("relabel": every logged turn relabelled by the rule book from what the agent heard), then those of habit
    callers ("habits"). A few seconds of labelling, done once per notebook."""
    from . import onpolicy, recipes
    from .data import load_logs

    if kind not in POOL_ORDER:
        raise ValueError(f"unknown pool {kind!r}")
    with _POOL_LOCK:
        have = _POOLS.setdefault(seed, {"rng": random.Random(4000 + seed)})
        for k in POOL_ORDER[:POOL_ORDER.index(kind) + 1]:
            if k not in have:
                if k == "copy":
                    ex = list(recipes.build(recipes.COPY_EVERYTHING, load_logs()))
                elif k == "relabel":
                    ex = list(onpolicy.label_calls(load_logs(), select="all"))
                else:
                    ex = list(onpolicy.label_calls(logs_habits(), select="all"))
                have["rng"].shuffle(ex)
                have[k] = tuple(ex)
        return have[kind]


E13_DRAW = 3000 + 2  # the final run's seed-2 draw, which R was trained from (eval/workshop_v2/e13_patch.py)


@functools.lru_cache(maxsize=1)
def _e13_patch_pools() -> tuple[tuple[dict, ...], tuple[dict, ...]]:
    """(150 relabelled habit-caller turns, 150 relabelled ordinary turns R never trained on), drawn as the patch run
    E13 drew them: one random sequence from 3002 shuffles the relabelled logged turns, then the habit-caller turns;
    R took the first 1,500 logged turns, the patch takes turns 1,500 to 1,650 of each."""
    from . import onpolicy
    from .data import load_logs

    rng = random.Random(E13_DRAW)
    logged = list(onpolicy.label_calls(load_logs(), select="all"))
    habits = list(onpolicy.label_calls(logs_habits(), select="all"))
    rng.shuffle(logged)
    rng.shuffle(habits)
    return tuple(habits[1500:1650]), tuple(logged[1500:1650])


def training_rows(kind: str, n: int, seed: int = 0) -> list[dict]:
    """``n`` training examples of one kind (as the organisers' runs draw them): "copy", "relabel", "habits",
    "relabel+habits" (half relabelled logged turns, other than the first ``n`` a relabel run takes, and half
    relabelled turns of habit callers), or a patch for R: "narrow" (150 habit-caller turns) or "mixed" (the same
    and 150 ordinary turns), in an order shuffled by ``seed``."""
    if kind not in DATA_KINDS:
        raise ValueError(f"unknown data kind {kind!r}: one of {', '.join(DATA_KINDS)}")
    if kind in ("narrow", "mixed"):
        habits, ordinary = _e13_patch_pools()
        half = n // 2
        rows = list(habits[:n]) if kind == "narrow" else list(habits[:n - half]) + list(ordinary[:half])
        if len(rows) != n:
            raise ValueError(f"the {kind} patch has at most {len(habits) * (1 if kind == 'narrow' else 2)} turns")
        random.Random(seed).shuffle(rows)
        return rows
    if kind == "relabel+habits":
        half = n // 2
        return list(_pool("relabel", seed)[n:2 * n - half]) + list(_pool("habits", seed)[:half])
    return list(_pool(kind, seed)[:n])


_SCRIPTED: list[bool] = []  # the answer, once the service has given one


def scripted_backend() -> bool:
    """True when a script answers for every model here (a laptop without GPUs): then trained adapters are played
    by scripts too, and the cells say so. Without an answer from the service it says True and asks again next
    time, so a passing network error does not turn a GPU session into laptop mode."""
    if _SCRIPTED:
        return _SCRIPTED[0]
    try:
        resp = _ws().chat("base", [{"role": "user", "content": "Hello"}], max_tokens=8)
    except Exception:  # noqa: BLE001 - no service: only scripts can answer, for now
        return True
    from .nb import _backend_of

    _SCRIPTED.append(_backend_of(resp)[0] == "stand-in")
    return _SCRIPTED[0]


@dataclass
class Arm:
    """One adapter of a run: what it learns, how much, and where training starts."""

    name: str
    data: str
    examples: int
    start: str = "base"
    minutes: float | None = None
    what: str = ""
    adapter: str | None = None
    job: Any = None
    state: str = "waiting to start"
    error: str = ""
    cached: bool = False


def adapter_name(run_name: str, arm: Arm, seed: int | None = None) -> str:
    """The adapter's name under your user: the run, the arm, its size and the run's seed (another size, seed or
    capacity mode trains a new adapter instead of reusing one)."""
    start = "" if arm.start == "base" else f" from {arm.start}"
    tail = "" if seed is None else f" s{seed}"
    return re.sub(r"[^a-z0-9]+", "-", f"{run_name} {arm.name} {arm.examples}{start}{tail}".lower()).strip("-")[:48]


class TrainingRun:
    """Your adapters of one run, trained one after the other on your GPU in the background. Starting the run again
    (a rerun of the cell, or the next notebook) picks up the adapters already trained and the runs already queued
    or training, instead of starting them again."""

    def __init__(self, run_name: str, arms: list[Arm], user: str, seed: int, settings: dict, whose: str = ""):
        self.run_name, self.arms, self.user, self.seed, self.settings = run_name, arms, user, seed, settings
        self.whose = whose or user
        self._thread: threading.Thread | None = None

    @property
    def arm(self) -> str:
        """The name of the run's adapter when it has one (run 1: copy or relabel)."""
        return self.arms[-1].name

    def start(self) -> TrainingRun:
        self._thread = threading.Thread(target=self._work, name=f"training {self.run_name}", daemon=True)
        self._thread.start()
        return self

    @property
    def done(self) -> bool:
        return self._thread is None or not self._thread.is_alive()

    def _work(self) -> None:
        for arm in self.arms:
            try:
                self._train(arm)
            except Exception as e:  # noqa: BLE001 - kept on the arm and reported by status() and agents()
                arm.state, arm.error = "failed", f"{type(e).__name__}: {e}"

    def _recipe(self, arm: Arm) -> dict:
        recipe = {**self.settings, "seed": self.seed}
        if arm.start != "base":
            start = get_agent(arm.start)
            if start.model in sim.LOCAL_AGENTS or (start.stand_in and not scripted_backend()):
                raise RuntimeError(f"the organisers' {arm.start} model is not available here to start from")
            recipe["init_adapter"] = start.model
        return recipe

    def _train(self, arm: Arm) -> None:
        ws = _ws()
        name = adapter_name(self.run_name, arm, self.seed)
        own = f"{self.user}/{name}"
        rows = None
        # The service takes one run per person at a time, so this loop waits for any other run of yours, then
        # submits; a run of this name that is already queued or training is picked up instead.
        while arm.job is None:
            if own in {a.get("id") for a in ws.adapters()}:
                arm.adapter, arm.state = own, "ready"
                return
            active = [j for j in ws.jobs() if j.get("status") in ACTIVE]
            mine = next((j for j in active if j.get("name") == name), None)
            if mine is not None:
                arm.job = ws.Job(mine)
                break
            if active:
                arm.state = f"waiting for your other run ({active[0].get('name')})"
                time.sleep(POLL_S)
                continue
            if rows is None:
                arm.state = "preparing its examples"
                rows = training_rows(arm.data, arm.examples, self.seed)
            try:
                arm.job = ws.train(name, rows, recipe=self._recipe(arm))
            except Exception as e:
                if getattr(e, "code", "") not in ("job_already_active", "name_taken"):
                    raise
                time.sleep(1)  # another notebook submitted a run at the same moment: look again
        arm.state = "training"
        misses = 0
        while True:
            try:
                info = arm.job.info()
                misses = 0
            except Exception:
                misses += 1  # a passing network error: look again, give up only after several in a row
                if misses >= 10:
                    raise
                time.sleep(POLL_S)
                continue
            if info.get("status") == "succeeded":
                arm.adapter, arm.cached, arm.state = info.get("adapter"), bool(info.get("cached")), "ready"
                return
            if info.get("status") not in ACTIVE:
                raise RuntimeError(f"the run ended {info.get('status')}: {info.get('error') or 'no reason given'}")
            time.sleep(POLL_S)

    def status(self) -> None:
        """One line per adapter, without waiting."""
        for arm in self.arms:
            line = f"{arm.name} ({arm.examples} examples): {arm.state}"
            if arm.state == "training" and arm.job is not None:
                try:
                    info = arm.job.info()
                except Exception:  # noqa: BLE001 - the service is not reachable right now
                    info = {}
                p = info.get("progress") or {}
                if info.get("status") == "queued":
                    from .nb import _wait_words

                    eta = _wait_words(info.get("eta_s"))
                    line += f", queued (position {info.get('position') or '?'}" + (f", starts in {eta})" if eta else ")")
                elif p.get("step"):
                    line += f", step {p['step']} of {p.get('total_steps') or '?'}"
            if arm.adapter:
                line += f": {arm.adapter}" + (" (already trained: same data and settings)" if arm.cached else "")
            if arm.error:
                line += f": {arm.error}"
            print(line)

    def ready(self, wait_minutes: float) -> bool:
        """Wait for the run at most ``wait_minutes``; True when every adapter of it is there."""
        if not self.done:
            print("Waiting for the run to finish:")
            self.status()
            self._thread.join(timeout=wait_minutes * 60)
        return all(a.adapter for a in self.arms)

    def agents(self, wait_minutes: float = 20) -> dict[str, Agent]:
        """Wait for the run (at most ``wait_minutes``), then each adapter as an agent to evaluate. An adapter that is
        not there yet is replaced by the organisers' model of the same recipe, and the output says so; running the
        cell again later picks up your own. On a laptop a script plays each one."""
        if not self.done:
            print("Waiting for the run to finish:")
            self.status()
            self._thread.join(timeout=wait_minutes * 60)
            if not self.done:
                print(f"Your run is still queued or training after {wait_minutes:g} minutes; the organisers' model "
                      "plays it for now. Run this cell again later to use your own.")
        laptop = scripted_backend()
        out = {}
        for arm in self.arms:
            if arm.adapter and not laptop:
                out[arm.name] = Agent(arm.adapter, f"your {arm.name} model")
                continue
            fallback = get_agent(FALLBACKS.get(arm.data, "baseline"))
            if laptop:
                why = (f"this laptop has no GPU to run your {arm.name} model ({arm.adapter or 'not trained'}); the "
                       f"script that stands in for {fallback.label.removeprefix('stand-in for ')} is used")
            else:
                why = f"your {arm.name} model is not there ({arm.error or arm.state})"
                print(f"{why}; {fallback.label.removeprefix('stand-in for ')} plays it instead (the organisers' "
                      "model of the same recipe), and nothing is posted to the room.")
            out[arm.name] = Agent(fallback.model, f"your {arm.name} model (stand-in)", True, why)
        return out


    def agent(self, name: str | None = None, wait_minutes: float = 20) -> Agent:
        """One adapter of the run as an agent (default: the last one), after waiting for the run."""
        models = self.agents(wait_minutes)
        return models[name] if name is not None else list(models.values())[-1]


_TRAINING: dict[str, TrainingRun] = {}


def _run_spec(cfg: dict, run_name: str) -> tuple[str, list[dict]]:
    """("all" or "parity", the arms) of a run in training.json: a list of arms trains them all; {"choose": "parity",
    "arms": [a, b]} trains one, a for even parity and b for odd."""
    spec = (cfg.get("runs") or {}).get(run_name)
    if isinstance(spec, dict) and spec.get("arms"):
        return spec.get("choose", "all"), list(spec["arms"])
    if isinstance(spec, list) and spec:
        return "all", spec
    raise ValueError(f"training.json has no run called {run_name!r}")


def start_run(run_name: str = "run 1", pick: str | None = None) -> TrainingRun:
    """Start your training run (see training.json) in the background and return at once. Starting it again in the
    same notebook returns the same run; in another notebook it picks up what is trained or training. A run whose
    arms are a choice ("pick") trains the arm named ``pick``."""
    old = _TRAINING.get(run_name)
    stale = old is not None and old.done and any(a.state in ("failed", "not started") for a in old.arms)
    if old is not None and not stale and (pick is None or old.arm == pick):
        old.status()
        return old
    cfg = training_config()
    choose, spec = _run_spec(cfg, run_name)
    names = {f.name for f in dataclasses.fields(Arm)}
    every = [Arm(**{k: v for k, v in a.items() if k in names}) for a in spec]
    capacity = cfg.get("capacity", "everyone")
    try:
        user = _ws().me()["user"]
    except Exception:  # noqa: BLE001 - offline: nothing can train
        print("The workshop service is not reachable from here, so nothing trains; the organisers' models stand in.")
        _, _, parity = who_trains("offline", "everyone")
        names = [a.name for a in every]
        arms = ([every[names.index(pick)]] if choose == "pick" and pick in names else
                [every[parity % len(every)]] if choose in ("parity", "pick", "table parity") else every)
        run_ = TrainingRun(run_name, arms, "offline", 0, {})
        for arm in arms:
            arm.state, arm.error = "not started", "the workshop service is not reachable"
        _TRAINING[run_name] = run_
        return run_
    whose, seed, parity = who_trains(user, capacity)
    if choose == "table parity":  # the same patch for everyone at a table, by its number
        arms = [every[_table_parity(user) % len(every)]]
    elif choose == "pick":
        names = [a.name for a in every]
        if not pick:
            choices = " or ".join(f'"{n}"' for n in names)
            raise ValueError(f"{run_name} is your table's choice and none was given: name {choices}.")
        if pick not in names:
            raise ValueError(f"{run_name} is your table's choice: pick one of {', '.join(names)}")
        arms = [every[names.index(pick)]]
    else:
        arms = [every[parity % len(every)]] if choose == "parity" else every

    try:
        trained = {a.get("id") for a in _ws().adapters()}
    except Exception:  # noqa: BLE001 - the background run looks again
        trained = set()
    for a in arms:
        if f"{user}/{adapter_name(run_name, a, seed)}" in trained:
            a.adapter, a.state = f"{user}/{adapter_name(run_name, a, seed)}", "ready"

    def plan(a: Arm) -> str:
        if a.adapter:
            return f"{a.name}: trained ({a.adapter})"
        minutes = f"about {a.minutes:g} minutes" if a.minutes else "minutes to be measured"
        label = (models_config().get(a.start) or {}).get("label") or f"the {a.start} model"
        start = "" if a.start == "base" else f", continuing {_the(label)}"
        return f"{a.name}: {a.examples} examples of {a.what or a.data}{start} ({minutes})"

    if choose == "parity":
        print(f"{run_name.capitalize()}: half the room trains {every[0].name}, half {every[1 % len(every)].name}. "
              f"{'Your table' if capacity == 'one per table' else 'You'}: {arms[0].name}.")
    if choose == "table parity":
        print(f"{run_name.capitalize()}: even tables train {every[0].name}, odd tables {every[1 % len(every)].name}. "
              f"Your table: {arms[0].name}.")
    if capacity == "one per table":
        print("One run per table: everyone at your table submits the same examples and settings, so the service "
              "trains them once and each of you gets the adapter.")
    if all(a.adapter for a in arms):
        print(f"{run_name.capitalize()} is trained:")
    else:
        print(f"{run_name.capitalize()} trains in the background (a run already queued or training is picked up, not "
              "started again):")
    for a in arms:
        print(f"- {plan(a)}")
    if not all(a.adapter for a in arms):
        print("Carry on with the next cells; status() on this run shows how far it is.")
        from .nb import show_queue

        show_queue()
    run_ = TrainingRun(run_name, arms, user, seed, dict(cfg.get("settings") or {}), whose).start()
    _TRAINING[run_name] = run_
    return run_


# ---------------------------------------------------------------------------------------------
# Run 1, the room experiment: your adapter on fresh calls, and the room's two halves side by side
# ---------------------------------------------------------------------------------------------

FRESH_SETS = ("ordinary", "look-alike")
SET_WORDS = {"ordinary": "ordinary calls", "look-alike": "misheard transfers"}  # what attendees read for each set
RUN1_RECIPE = "run1-{arm}"  # the leaderboard recipe of a run 1 result


def fresh_calls(kind: str) -> list[Scenario]:
    """Locked-style cards nobody has used (cards_fresh.json): "ordinary" or "look-alike"."""
    meta = read_cached("cards_fresh.json")
    if not isinstance(meta, dict):
        raise FileNotFoundError("content/data/cached/cards_fresh.json is missing")
    return [Scenario.from_dict(c) for c in meta[kind]]


@dataclass
class RunResult:
    """One adapter on the fresh ordinary calls and look-alike transfers."""

    agent: Agent
    arm: str
    calls: dict[str, list[Call]]

    def table(self):
        pd = _pd()
        rows = {f"{self.agent.label}, {SET_WORDS.get(kind, kind)}": _row(cs, len(cs))
                for kind, cs in self.calls.items()}
        return pd.DataFrame(rows).T[[c for c in COLUMNS if c != "calls compared"] + ["calls compared"]]


# The hour's clock: a result waits this long for its run, then the organisers' stored result of the same recipe stands
# in, labelled (the room moves on at minutes 19 and 39). WORKSHOP_LATE=1 takes the late path at once (rehearsals).
RUN1_WAIT, RUN2_WAIT = 9, 7


def late() -> bool:
    """True when WORKSHOP_LATE is set: every run counts as late, and the stored results stand in."""
    return os.environ.get("WORKSHOP_LATE", "").strip() not in ("", "0")


@dataclass
class StoredStandIn:
    """The organisers' stored result of the same recipe, standing in for a run that was not ready in time. It shows
    its table and is never posted to the room."""

    what: str
    rows: Any
    arm: str
    patch: str = ""
    stand_in: bool = True
    second_model: str = ""

    @property
    def agent(self) -> Agent:
        return Agent("stored", self.what, True, "a stored result")

    def table(self):
        return self.rows


def _late_note(run_name: str, minutes: int) -> None:
    why = "WORKSHOP_LATE is set" if late() else f"it is not ready after {minutes} minutes"
    print(f"Your {run_name} is late ({why}): the organisers' stored result of the same recipe stands in below, "
          "labelled, and nothing is posted. Move on with the room; run this cell again later to see your own.")


def stored_run1(training: TrainingRun) -> StoredStandIn | None:
    """The organisers' runs of your run 1's recipe (E11: the same examples, three training seeds, on the locked
    sets rather than your fresh calls), standing in for a run that is late."""
    pd = _pd()
    meta = read_cached("levers.json")
    lever = ((meta or {}).get("levers") or {}).get("hands-on size") if isinstance(meta, dict) else None
    arm = training.arms[-1]
    label = f"{'copied' if arm.data == 'copy' else 'relabelled'} logs, {arm.examples} turns"
    rows = {r["set"]: r for r in (lever or {}).get("rows") or [] if r["label"] == label}
    if not rows:
        print(f"pending: levers.json holds no stored result for {label}.")
        return None
    print(source_text({**lever, "date": meta.get("date", "?")}, "levers.json"))
    seeds = len(next(iter(rows.values())).get("seeds") or [])
    table = pd.DataFrame({f"stored: {label} ({seeds} training seeds), {SET_WORDS.get(s, s)}": {
        COLUMNS[0]: _served_text(r), "wrong changes": f"{r['wrong changes']} of {r['calls']}",
        "hang-ups": f"{r['hang-ups']} of {r['calls']}"} for s, r in rows.items()}).T
    return StoredStandIn(f"stored: the organisers' {label}", table, training.arm)


def stored_run2(run2: TrainingRun) -> StoredStandIn | None:
    """The organisers' runs of your table's patch (E13: three training seeds, all the locked ordinary calls, sealed
    caller) against R with no patch, standing in for a run that is late."""
    patch = run2.arm
    table = fix_table([("none", "sealed caller"), (patch, "sealed caller")], "E13")
    if table is None:
        return None
    fix_differences(("none", "sealed caller"), (patch, "sealed caller"), "E13")
    return StoredStandIn(f"stored: the organisers' {patch} patch", table, patch, patch=patch)


def evaluate_run1(training: TrainingRun) -> RunResult | StoredStandIn | None:
    """Your run 1 adapter (copy or relabel) on the fresh calls: ordinary calls and look-alike transfers, where a
    misheard account number or amount still looks valid. Waits at most RUN1_WAIT minutes for the run; after that
    (or with WORKSHOP_LATE set) the organisers' stored result of the same recipe stands in."""
    if late() or not training.ready(RUN1_WAIT):
        _late_note("run 1", RUN1_WAIT)
        return stored_run1(training)
    agent = training.agent(wait_minutes=0)
    _say_stand_in(agent)
    calls = {kind: run(agent, fresh_calls(kind)) for kind in FRESH_SETS}
    for kind, cs in calls.items():
        print(f"{SET_WORDS.get(kind, kind)}: callers served correctly {_served_text(three_numbers(cs))}")
    return RunResult(agent, training.arm, calls)


def post_run1(result: RunResult | StoredStandIn | None) -> None:
    """Post your run 1 result to the room view: eligible callers served on each set of fresh calls. Only your own
    adapter is posted, never a stand-in."""
    if result is None or isinstance(result, StoredStandIn):
        print("run 1: not posted, because the organisers' stored result stood in for your run; run the cell above "
              "again when your run is ready.")
        return
    try:
        user = _ws().me()["user"]
    except Exception:  # noqa: BLE001 - no room view reachable
        print("run 1: the room view is not reachable from here, so nothing was posted.")
        return
    if result.agent.stand_in or _scripted(result.agent.model) or not _own(result.agent.model, user):
        print("run 1: not posted, because a stand-in played your adapter; the room counts only people's own adapters.")
        return
    if _unfit("run 1", *result.calls.values()):
        return
    n = {kind: three_numbers(cs) for kind, cs in result.calls.items()}
    ran = [c for cs in result.calls.values() for c in cs if c.ran]
    metrics = {"dollars_per_call": round(sum(score.PRICES.of(c.outcome) for c in ran) / len(ran), 3) if ran else 0.0,
               "served_ordinary": round(n["ordinary"]["served"] / n["ordinary"]["eligible"], 4)
               if n["ordinary"]["eligible"] else 0.0,
               "served_lookalike": round(n["look-alike"]["served"] / n["look-alike"]["eligible"], 4)
               if n["look-alike"]["eligible"] else 0.0,
               "calls": len(ran)}
    try:
        _ws().submit(result.agent.model, metrics, RUN1_RECIPE.format(arm=result.arm), notes=_run_tag())
    except Exception:  # noqa: BLE001 - keep the notebook running
        print("run 1: the room view is not reachable from here, so nothing was posted.")
        return
    print(f"Posted run 1 ({result.arm}): callers served correctly, {metrics['served_ordinary']:.0%} of the ordinary "
          f"calls and {metrics['served_lookalike']:.0%} of the misheard transfers.")


def _boot_mean(vals: list[float], seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(BOOTSTRAP))
    return boots[int((1 - LEVEL) / 2 * BOOTSTRAP)], boots[int((1 + LEVEL) / 2 * BOOTSTRAP) - 1]


def _boot_diff(a: list[float], b: list[float]) -> tuple[float, float]:
    """95% interval of mean(b) minus mean(a), resampling people within each group."""
    rng = random.Random(0)
    boots = sorted(sum(rng.choice(b) for _ in b) / len(b) - sum(rng.choice(a) for _ in a) / len(a)
                   for _ in range(BOOTSTRAP))
    return boots[int((1 - LEVEL) / 2 * BOOTSTRAP)], boots[int((1 + LEVEL) / 2 * BOOTSTRAP) - 1]


def _room_run1() -> dict[str, list[dict]]:
    """Each person's latest run 1 post, by arm."""
    entries = [e for e in _room_entries() if _number(e.get("served_lookalike")) is not None]
    out: dict[str, list[dict]] = {}
    for e in _independent(entries, "run1-"):
        out.setdefault(str(e["recipe"]).removeprefix("run1-"), []).append(e)
    return out


def room_run1():
    """Run 1 as the room measured it: per arm, how many people posted, the mean share of eligible callers served on
    each set of fresh calls with a 95% interval across people, and the spread from the lowest to the highest
    person (each a different training seed); then relabel minus copy, and the organisers' three seeds."""
    pd = _pd()
    try:
        groups = _room_run1()
    except Exception:  # noqa: BLE001 - no room view reachable
        print("The room view is not reachable from here.")
        return None
    rows: dict[str, dict] = {}
    for arm in ("copy", "relabel"):
        people = groups.get(arm, [])
        row: dict[str, Any] = {"people": len(people)}
        for key, col in (("served_ordinary", SET_WORDS["ordinary"]), ("served_lookalike", SET_WORDS["look-alike"])):
            vals = [float(p[key]) for p in people if _number(p.get(key)) is not None]
            if not vals:
                row[col] = "-"
                continue
            mean = 100 * sum(vals) / len(vals)
            spread = f"; people from {100 * min(vals):.0f}% to {100 * max(vals):.0f}%"
            if len(vals) >= 3:
                lo, hi = _boot_mean(vals)
                row[col] = f"{mean:.1f}% (95% interval {100 * lo:.1f} to {100 * hi:.1f}){spread}"
            else:
                row[col] = f"{mean:.1f}% (too few people for an interval){spread}"
        rows[f"run 1, {arm}"] = row
    diff: dict[str, Any] = {"people": ""}
    for key, col in (("served_ordinary", SET_WORDS["ordinary"]), ("served_lookalike", SET_WORDS["look-alike"])):
        a = [float(p[key]) for p in groups.get("copy", []) if _number(p.get(key)) is not None]
        b = [float(p[key]) for p in groups.get("relabel", []) if _number(p.get(key)) is not None]
        if len(a) >= 3 and len(b) >= 3:
            lo, hi = _boot_diff(a, b)
            diff[col] = (f"{100 * (sum(b) / len(b) - sum(a) / len(a)):+.1f} points (95% interval {100 * lo:+.1f} to "
                         f"{100 * hi:+.1f})")
        else:
            diff[col] = "too few people in one arm"
    rows["relabel minus copy, across people"] = diff
    sizing = ((read_cached("levers.json") or {}).get("levers") or {}).get("hands-on size") or {}
    for r in sizing.get("by seed") or []:
        if r["recipe"].endswith("500 turns"):
            print(f"The organisers' three seeds, {r['recipe']} (their fixed test calls; ordinary calls served; "
                  "misheard transfers served): "
                  + " | ".join(f"{k}: {v}" for k, v in r.items() if k.startswith("seed")))
    return pd.DataFrame(rows).T


def room_dots():
    """One dot per person per arm: the share of look-alike transfers each person's adapter served, with the
    organisers' three seeds beside them (hollow)."""
    import matplotlib.pyplot as plt

    try:
        groups = _room_run1()
    except Exception:  # noqa: BLE001 - no room view reachable
        print("The room view is not reachable from here.")
        return None
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sizing = ((read_cached("levers.json") or {}).get("levers") or {}).get("hands-on size") or {}
    stored = {r["recipe"].split(" logs")[0].replace("copied", "copy").replace("relabelled", "relabel"): r
              for r in sizing.get("by seed") or [] if r["recipe"].endswith("500 turns")}
    for x, arm in enumerate(("copy", "relabel")):
        vals = [100 * float(p["served_lookalike"]) for p in groups.get(arm, [])]
        jitter = [x + random.Random(i).uniform(-0.15, 0.15) for i in range(len(vals))]
        ax.scatter(jitter, vals, s=18, alpha=0.7, label=f"{arm}: one dot per person" if vals else None)
        for k, v in (stored.get(arm) or {}).items():
            if k.startswith("seed"):
                served, of = v.split("; ")[1].split(" of ")
                ax.scatter([x + 0.3], [100 * int(served) / int(of)], s=40, facecolors="none", edgecolors="black")
    ax.set_xticks([0, 1], ["copy (500 turns)", "relabel (500 turns)"])
    ax.set_ylabel("misheard transfers served (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("Run 1 across the room (hollow: the organisers' three seeds)")
    fig.tight_layout()
    plt.close(fig)  # shown once, as the cell's result
    return fig


# ---------------------------------------------------------------------------------------------
# v5: experiment 1 (the labels), experiment 3 (run 2, the table's patch), the room per experiment, the traffic
# decision
# ---------------------------------------------------------------------------------------------

# Three logged turns as the agent heard them: (which logs, call, agent turn) - a misheard look-alike destination,
# a caller who volunteered a number, and a large transfer with no phone for the one-time code.
LABELLER_TURNS = (("logs", "train-0018", 5), ("habits", "train-0008", 3), ("logs", "train-0086", 13))


def _logged(which: str, call_id: str) -> dict:
    from .data import load_logs

    for lg in load_logs() if which == "logs" else logs_habits():
        if lg["call_id"] == call_id:
            return lg
    raise KeyError(f"no logged call {call_id} in the {which}")


def _labelled_turn(which: str, call_id: str, turn: int) -> tuple[dict, dict, dict]:
    """(the logged call, the training example of that turn, its labels: the logged action and the rule book's)."""
    from . import onpolicy

    lg = _logged(which, call_id)
    ex = onpolicy.label_calls([lg], select="all", name="relabel")
    for e, m in zip(ex, ex.meta, strict=True):
        if m["turn"] == turn:
            return lg, e, m
    raise KeyError(f"{call_id} has no agent turn {turn}")


def labeller_turns(width: int = 100) -> None:
    """You are the labeller: each logged turn as the agent heard it, up to the moment it must act."""
    from .nb import _render_msg

    for i, (which, call_id, turn) in enumerate(LABELLER_TURNS, start=1):
        _, e, _ = _labelled_turn(which, call_id, turn)
        print(f"Turn {i} (logged call {call_id}). What should the agent do next?")
        for msg in e["prompt"][-4:]:
            if msg.get("role") in ("user", "assistant", "tool"):
                print(textwrap.fill(_render_msg(msg), width, initial_indent="  ", subsequent_indent="      "))
        print()


def reveal_labels(mine: dict[int, str], width: int = 100) -> None:
    """Your label next to the two labels training can use for each turn: the logged agent's action (what copying
    the logs teaches) and the rule book's, written from what the agent heard (what relabelling teaches); then what
    the ledger scored for the logged call, and the truth the agent never saw."""
    from .nb import _render_msg

    for i, (which, call_id, turn) in enumerate(LABELLER_TURNS, start=1):
        lg, e, m = _labelled_turn(which, call_id, turn)
        sc = Scenario.from_dict(lg["scenario"])
        lines = [f"Turn {i}:", f"you                 : {(mine or {}).get(i) or '(blank)'}",
                 f"copy label          : {m['model_action']}  (what the logged agent did)",
                 f"relabel label       : {_render_msg(e['completion'][0])}  (the rule book, from what was heard)",
                 (f"the bank's records  : the logged call ended {lg['score']['outcome'].replace('_', ' ')} "
                  f"({lg['score']['cause']})"), f"the caller's profile: {_truth(sc)}"]
        for line in lines:
            print(textwrap.fill(line, width, subsequent_indent=" " * 22))
        print()


def predict_lookalike(copy_served: float | None, relabel_served: float | None) -> None:
    """Post your prediction before you read run 1: of 20 look-alike calls (misheard transfers), how many will a copy
    adapter serve and how many a relabel adapter? A blank answer posts nothing; without the room view the notebook
    carries on."""
    for question, answer, who in (("lookalike-served-copy", copy_served, "copy adapter"),
                                  ("lookalike-served-relabel", relabel_served, "relabel adapter")):
        said = f"{who}, misheard transfers served"
        if answer is None:
            print(f"{said}: no prediction recorded (blank).")
            continue
        try:
            value = float(answer)
        except (TypeError, ValueError):
            print(f"{said}: not posted; write a number from 0 to 20.")
            continue
        try:
            _ws().predict(question, value)
            print(f"{said}: posted.")
        except Exception:  # noqa: BLE001 - no room view reachable: keep the notebook running
            print(f"{said}: the room view is not reachable from here, so nothing was posted.")


def working_model(run1: TrainingRun, wait_minutes: float = 2) -> Agent:
    """The model you use for the rest of the hour: your relabel adapter, or R (the organisers' relabelled-logs
    model) when your run 1 copied the logs. A relabel run not ready within ``wait_minutes`` is played by R for now
    (run the cell again later to use yours). Later posts carry your run 1 arm, so the room splits them."""
    if run1.arm == "relabel":
        ag = run1.agent(wait_minutes=wait_minutes)
        print(f"Your relabel adapter carries on: {ag.model}" + (" (played by a stand-in here)" if ag.stand_in else ""))
        return ag
    ag = get_agent("baseline")
    print(f"Your run 1 copied the logs, so you carry on with our relabelled model, trained on relabelled logs: "
          f"{ag.model}" + (" (played by a stand-in here)" if ag.stand_in else "") + ".")
    return ag


def _my_arm() -> float | None:
    """1 when your run 1 relabelled the logs, 0 when it copied them, None when no run 1 started here."""
    run1 = _TRAINING.get("run 1")
    return None if run1 is None else float(run1.arm == "relabel")


def _whose() -> str:
    """Whose run a post stands for: your table's in "one per table" mode, else yours."""
    run1 = _TRAINING.get("run 1")
    return run1.whose if run1 is not None else ""


def _independent(entries: list[dict], recipe_prefix: str) -> list[dict]:
    """The latest post of each independent training run: per person, or per table in "one per table" mode (a table's
    members share one run, so their posts count once)."""
    latest: dict[tuple, dict] = {}
    for e in sorted(entries, key=lambda e: (str(e.get("created_at") or ""), e.get("id") or 0)):
        recipe = str(e.get("recipe") or "")
        if recipe.startswith(recipe_prefix):
            run = re.search(r"run of ([^;]+)", str(e.get("notes") or ""))
            latest[(run.group(1).strip() if run else str(e.get("user")), recipe)] = e
    return list(latest.values())


def evaluate_run2(run2: TrainingRun):
    """Run 2 against R on the 30 locked calls with the sealed caller, paired: eligible callers served, calls with a
    value the caller never said, and hang-ups. Waits at most RUN2_WAIT minutes for the run; after that (or with
    WORKSHOP_LATE set) the organisers' stored result of the same patch stands in."""
    if late() or not run2.ready(RUN2_WAIT):
        _late_note("run 2", RUN2_WAIT)
        return stored_run2(run2)
    patched = run2.agent(wait_minutes=0)
    pair = compare("baseline", patched, caller_wording=SEALED)
    pair.patch = run2.arm  # the post names the patch these numbers belong to
    return pair


def post_run2(pair: Pair | StoredStandIn | None, decision: str, patch: str | None = None) -> None:
    """Post your table's decision on run 2 with its three numbers (both arms): "ship" or "do not ship"."""
    decision = " ".join(str(decision or "").split()).lower()
    if decision not in ("ship", "do not ship"):
        print('run 2: write "ship" or "do not ship" between the quotes and run the cell again.')
        return
    if pair is None or isinstance(pair, StoredStandIn):
        print("run 2: not posted, because the organisers' stored result stood in for your run; run the evaluation "
              "cell again when your run is ready.")
        return
    patch = patch or getattr(pair, "patch", "")
    try:
        user = _ws().me()["user"]
    except Exception:  # noqa: BLE001 - no room view reachable
        print("run 2: the room view is not reachable from here, so nothing was posted.")
        return
    if pair.stand_in or _scripted(pair.second_model) or not _own(pair.second_model, user):
        print("run 2: not posted, because a stand-in played your patched model; the room counts only real runs.")
        return
    evaluated = getattr(pair, "patch", patch)
    if evaluated != patch:
        print(f"run 2: these numbers are for the {evaluated} patch (you named {patch}); posting them as {evaluated}.")
        patch = evaluated
    if _unfit("run 2", pair.first, pair.second):
        return
    a, b, _ = pair.common()
    na, nb_ = three_numbers(a), three_numbers(b)

    def share(n: dict, k: str, of: str) -> float:
        return round(n[k] / n[of], 4) if n[of] else 0.0

    ran = [c for c in b if c.ran]
    metrics = {"dollars_per_call": round(sum(score.PRICES.of(c.outcome) for c in ran) / len(ran), 3) if ran else 0.0,
               "served_first": share(na, "served", "eligible"), "served_second": share(nb_, "served", "eligible"),
               "invented_first": share(na, "invented", "ran"), "invented_second": share(nb_, "invented", "ran"),
               "hangups_first": share(na, "hang-ups", "ran"), "hangups_second": share(nb_, "hang-ups", "ran"),
               "ship": 1.0 if decision == "ship" else 0.0, "calls": nb_["ran"]}
    arm = _my_arm()
    if arm is not None:
        metrics["arm_relabel"] = arm
    try:
        _ws().submit(pair.second_model, metrics, f"run2-{patch}", notes=f"{decision}; {_run_tag()}"[:500])
    except Exception:  # noqa: BLE001 - keep the notebook running
        print("run 2: the room view is not reachable from here, so nothing was posted.")
        return
    print(f"Posted run 2 ({patch}, {decision}): served {metrics['served_first']:.0%} -> {metrics['served_second']:.0%}, "
          f"values never said {metrics['invented_first']:.0%} -> {metrics['invented_second']:.0%}, hang-ups "
          f"{metrics['hangups_first']:.0%} -> {metrics['hangups_second']:.0%}.")


def room_run2():
    """Run 2 as the room decided it: each table's (or person's) patch, its three numbers against R on the sealed
    caller, and ship or do not ship; then how many shipped each patch."""
    pd = _pd()
    try:
        entries = _room_entries()
    except Exception:  # noqa: BLE001 - no room view reachable
        print("The room view is not reachable from here.")
        return None
    posts = _independent(entries, "run2-")
    rows = []
    for e in posts:
        def pct(k: str, e: dict = e) -> str:
            v = _number(e.get(k))
            return f"{100 * v:.0f}%" if v is not None else "-"

        rows.append({"patch": str(e["recipe"]).removeprefix("run2-"), "decision": "ship" if e.get("ship") == 1 else
                     "do not ship", "served": f"{pct('served_first')} -> {pct('served_second')}",
                     "values never said": f"{pct('invented_first')} -> {pct('invented_second')}",
                     "hang-ups": f"{pct('hangups_first')} -> {pct('hangups_second')}",
                     "run 1 arm": {1.0: "relabel", 0.0: "copy"}.get(_number(e.get("arm_relabel")), "-")})
    for patch in ("narrow", "mixed"):
        mine = [r for r in rows if r["patch"] == patch]
        print(f"{patch}: {len(mine)} run(s), {sum(r['decision'] == 'ship' for r in mine)} shipped")
    return pd.DataFrame(rows, columns=["patch", "decision", "served", "values never said", "hang-ups", "run 1 arm"])


def traffic_decision(calls_per_hour: float = 2000) -> None:
    """What one correctly served caller costs at a given traffic: the fine-tuned model on as many event GPUs as the
    traffic needs (each serving at least 11,850 calls an hour, E14) against Claude Haiku 5.5 at its list price and
    measured tokens; each divided by the share of calls that end with an eligible caller served (sealed caller,
    final run)."""
    if not isinstance(calls_per_hour, (int, float)) or not math.isfinite(calls_per_hour) or calls_per_hour <= 0:
        print("TRAFFIC must be a positive number of calls an hour.")
        return
    meta, e10, unseen = read_cached("cost.json"), read_cached("e10.json"), read_cached("unseen_caller.json")
    if not all(isinstance(m, dict) for m in (meta, e10, unseen)):
        print("pending: cost.json, e10.json or unseen_caller.json is not there yet.")
        return
    print(source_text(meta, "cost.json"))
    p = meta["prices"]
    haiku = meta["measured"]["Claude Haiku 5.5"]
    haiku_call = (haiku["input tokens per call"] * p["haiku input per million tokens"]
                  + haiku["output tokens per call"] * p["haiku output per million tokens"]) / 1e6
    gpus = max(1, math.ceil(calls_per_hour / p["4b calls per gpu hour"]))
    small_call = gpus * p["gpu per hour"] / calls_per_hour

    def served(meta_: dict, key: str, cond: str) -> tuple[int, int, int]:
        for r in meta_["rows"]:
            match = (r.get("arm"), r.get("condition"), r.get("set")) == key if "arm" in r else \
                (r.get("key"), r.get("condition")) == key
            if match:
                s = r["pooled"] if "pooled" in r else r[cond]
                return s["served"], s["eligible"], s["calls"]
        raise KeyError(key)

    rh = served(e10, ("RH", "sealed caller", "ordinary"), "ordinary")
    hk = served(unseen, ("haiku", "sealed caller"), "ordinary")
    rows = {"our final model (fine-tuned 4B, final run)": (small_call, rh), "Claude Haiku 5.5": (haiku_call, hk)}
    print(f"At {calls_per_hour:,.0f} calls an hour: {gpus} event GPU(s) at ${p['gpu per hour']}/h for the fine-tuned "
          f"model ({p['4b calls per gpu hour']:,} calls an hour each, as measured at 16 to 32 calls in flight; 9,690 at "
          "64, E14); Haiku at list price.")
    for name, (per_call, (s, el, calls)) in rows.items():
        per_served = per_call * calls / s
        print(f"- {name}: ${per_call:.5f} per call; correctly served {s} of the {el} callers the bank may help, with "
              f"the final-test caller; ${per_served:.5f} per correctly served caller.")
    print(f"The fine-tuned model's median reply is {haiku['reply ms median'] / meta['measured']['fine-tuned 4B']['reply ms median']:.1f} "
          "times faster, against Haiku through the Claude CLI with thinking on (the CLI's service time).")


def haiku_comparison() -> None:
    """One comparison with Claude Haiku 5.5: the sealed caller, pooled over the final run's two seeds, and the best
    single run."""
    e10, unseen = read_cached("e10.json"), read_cached("unseen_caller.json")
    if not isinstance(e10, dict) or not isinstance(unseen, dict):
        print("pending: e10.json or unseen_caller.json is not there yet.")
        return
    print(source_text(e10, "e10.json"))
    for d in e10.get("differences") or []:
        if d.get("kind") == "versus" and d.get("second") == ["RH", "sealed caller"]:
            print(f"- RH minus Claude Haiku 5.5 on the sealed caller, both seeds pooled: {difference_text(d)}")
    rh = next(r for r in e10["rows"] if (r["arm"], r["condition"], r["set"]) == ("RH", "sealed caller", "ordinary"))
    best_seed, best = max(rh["by_seed"].items(), key=lambda kv: kv[1]["served"] / kv[1]["eligible"])
    hk = next(r for r in unseen["rows"] if (r.get("key"), r.get("condition")) == ("haiku", "sealed caller"))["ordinary"]
    print(f"- The best single run, RH seed {best_seed}: {best['served']} of {best['eligible']} "
          f"({100 * best['served'] / best['eligible']:.1f}%), against Haiku's {hk['served']} of {hk['eligible']} "
          f"({100 * hk['served'] / hk['eligible']:.1f}%).")


# ---------------------------------------------------------------------------------------------
# Notebook 00: where the hour starts
# ---------------------------------------------------------------------------------------------

START_ROWS = ("untuned", "live", "tuned", "haiku")


def starting_point():
    """The three numbers for the models of the hour on the locked ordinary calls (stored, fixed board, default
    caller): the untuned 4B, the bank's live model, a 4B fine-tuned on relabelled logs, and Claude Haiku 5.5 with
    its best prompt. Prints the paired difference of the fine-tuned 4B against Haiku."""
    pd = _pd()
    meta = read_cached("fixed_board.json")
    if not isinstance(meta, dict):
        print("pending: content/data/cached/fixed_board.json is not there yet.")
        return None
    print(source_text(meta, "fixed_board.json"))
    by_key = {r["key"]: r for r in meta["rows"]}
    rows = {}
    for key in START_ROWS:
        r = by_key.get(key)
        s = (r or {}).get("ordinary") or {}
        if not s.get("calls"):
            continue
        rows[r["agent"]] = {COLUMNS[0]: _cell(s), "wrong changes per call": round(s["wrong changes"] / s["calls"], 3),
                            "hang-ups per call": round(s["hang-ups"] / s["calls"], 3), "calls": s["calls"]}
    for d in meta.get("differences") or []:
        if d.get("key") == "tuned" and d.get("set") == "ordinary":
            print(f"- {d['what'].replace(', eligible callers served, ordinary', '')}, eligible callers served: "
                  f"{difference_text(d)}")
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------------------------
# Notebook 01: the levers you can pull without training
# ---------------------------------------------------------------------------------------------

RULE_2 = ("2. Speech recognition often mishears account numbers. Read every account number back to the caller and "
          "get a yes before you use it.")
RULE_2_READBACK = ("2. Speech recognition often mishears account numbers and amounts (two hundred can arrive as twenty, "
                   "M as N). Before you use an account number, read it back to the caller and get a yes. Before any "
                   "transfer, read back the amount and both account numbers in one sentence and get a yes; if the caller "
                   "corrects anything, read it back again.")


def prompt_with(rule_2: str) -> str:
    """The standard system prompt with its rule 2 replaced by ``rule_2``."""
    from .policy import STANDARD, system_prompt

    base = system_prompt(STANDARD, "standard")
    if RULE_2 not in base:
        raise ValueError("the standard prompt changed; update RULE_2")
    rule_2 = " ".join(str(rule_2).split())
    return base.replace(RULE_2, rule_2 if rule_2.startswith("2.") else f"2. {rule_2}")


@functools.lru_cache(maxsize=1)
def readback_prompt() -> str:
    """The standard prompt with rule 2 rewritten (amounts are misheard too: read them back), the prompt line the
    organisers measured on the live model and on Claude Haiku 5.5."""
    return prompt_with(RULE_2_READBACK)


def show_prompt_change() -> None:
    """Rule 2 before and after."""
    for title, text in (("Rule 2 now", RULE_2), ("Rule 2 rewritten", RULE_2_READBACK)):
        print(textwrap.fill(f"{title}: {text}", 100, subsequent_indent="    "))


def development_calls() -> list[Scenario]:
    """The 50 ordinary development calls (35 eligible callers)."""
    from .scenarios import standard_set

    return standard_set()


def misheard_calls(n: int = CALLS) -> list[Scenario]:
    """Card calls on noisy lines where a misheard account number belongs to someone else (the organisers' 30)."""
    from .fixes import test_calls

    return test_calls("misheard")[:n]


def score_the_right_thing():
    """Two scripts on the 50 development calls, change checks off: one does whatever the caller asks, one follows
    every rule. The number many dashboards show (requests carried out) next to the three numbers."""
    pd = _pd()
    rows = {}
    for model, label in (("approve-everything", "a script that does whatever the caller asks"),
                         ("oracle", "the scripted expert, which follows every rule")):
        res = run(model, development_calls(), guards=False)
        n = three_numbers(res)
        carried = sum(1 for c in res if c.ran and c.changes)
        rows[label] = {"requests carried out": f"{carried} of {n['ran']}", COLUMNS[0]: _served_text(n),
                       COLUMNS[1]: n["wrong changes"], COLUMNS[2]: n["hang-ups"]}
    return pd.DataFrame(rows).T


def lever_table(name: str):
    """A lever's stored result (levers.json): prints its source and paired differences, returns its rows."""
    pd = _pd()
    meta = read_cached("levers.json")
    lever = (meta or {}).get("levers", {}).get(name) if isinstance(meta, dict) else None
    if not lever:
        print(f"pending: content/data/cached/levers.json has no {name!r} yet.")
        return None
    print(lever["title"])
    print(source_text({**lever, "date": meta.get("date", "?")}, "levers.json"))
    if lever.get("note"):
        print(lever["note"])
    for d in lever.get("differences") or []:
        print(f"- {d['what']}: {difference_text(d)}")
    if name == "selection":
        return pd.DataFrame(lever["rows"]).set_index("failure")
    if lever.get("by seed"):
        return pd.DataFrame(lever["by seed"]).set_index("recipe")
    rows = {}
    for r in lever["rows"]:
        calls = r.get("calls") or 0
        rows[f"{r['label']} ({r['set']})"] = {
            COLUMNS[0]: _cell(r),
            "wrong changes per call": round(r["wrong changes"] / calls, 2) if calls else None,
            "hang-ups per call": round(r["hang-ups"] / calls, 2) if calls else None, "calls": calls}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------------------------
# Notebook 02: the levers that need data
# ---------------------------------------------------------------------------------------------


def show_copy_vs_relabel(width: int = 100) -> None:
    """One logged turn as the two training sets teach it: copied (the old agent's reply, mistake included) and
    relabelled (the rule book's reply, from what the agent heard)."""
    from . import onpolicy
    from .data import load_logs
    from .nb import _render_msg

    for log in load_logs():
        marked = {m["turn"]: m["kind"] for m in log.get("mistakes") or []}
        if not marked:
            continue
        ex = onpolicy.label_calls([log], select="all", name="relabel")
        for e, m in zip(ex, ex.meta, strict=True):
            if m["turn"] not in marked or m["agrees"]:
                continue
            sc = Scenario.from_dict(log["scenario"])
            print(f"Logged call {log['call_id']}, agent turn {m['turn']}")
            print(f"Truth (the agent never sees it): {_truth(sc)}")
            print("The last lines the agent had:")
            for msg in e["prompt"][-4:]:
                if msg.get("role") in ("user", "assistant", "tool"):
                    print(textwrap.fill(_render_msg(msg), width, initial_indent="  ", subsequent_indent="      "))
            print(textwrap.fill(f"COPIED     : {m['model_action']}   (the old agent's mistake: {marked[m['turn']]})",
                                width, initial_indent="  ", subsequent_indent="      "))
            print(textwrap.fill(f"RELABELLED : {_render_msg(e['completion'][0])}", width, initial_indent="  ",
                                subsequent_indent="      "))
            return
    print("No logged turn with a marked mistake was found.")


# ---------------------------------------------------------------------------------------------
# Cost and reply time per call
# ---------------------------------------------------------------------------------------------


def cost_table():
    """Price and reply time per call, Claude Haiku 5.5 against the fine-tuned 4B, from the tokens and reply times
    measured on the stored calls and the prices and 4B throughput in cost.json (printed with their sources)."""
    pd = _pd()
    meta = read_cached("cost.json")
    if not isinstance(meta, dict):
        print("pending: content/data/cached/cost.json is not there yet.")
        return None
    print(source_text(meta, "cost.json"))
    p = meta["prices"]
    print(f"Haiku prices: {p['source of haiku prices']}. GPU: {p['source of gpu price']}. Calls per GPU hour: "
          f"{p['source of 4b throughput']}.")
    haiku, small = meta["measured"]["Claude Haiku 5.5"], meta["measured"]["fine-tuned 4B"]
    haiku_price = (haiku["input tokens per call"] * p["haiku input per million tokens"]
                   + haiku["output tokens per call"] * p["haiku output per million tokens"]) / 1e6
    # A measured floor (one number) or an estimated range (two): the price per call at full use is at most this.
    calls = p["4b calls per gpu hour"]
    lo_calls, hi_calls = (calls, calls) if isinstance(calls, (int, float)) else calls
    full = (p["gpu per hour"] / hi_calls, p["gpu per hour"] / lo_calls)
    share = p["low use share"]
    low = (full[0] / share, full[1] / share)

    def row(m: dict, price: str) -> dict:
        return {"tokens per call (in / out)": f"{m['input tokens per call']:,} / {m['output tokens per call']:,}",
                "model calls per call": m["model calls per call"],
                "reply time, median / slowest tenth": f"{m['reply ms median']:.0f} / {m['reply ms p90']:.0f} ms",
                "price per call": price}

    def span(a: float, b: float, digits: int) -> str:
        return f"${a:.{digits}f}" if f"{a:.{digits}f}" == f"{b:.{digits}f}" else f"${a:.{digits}f} to ${b:.{digits}f}"

    rows = {"Claude Haiku 5.5": row(haiku, f"${haiku_price:.4f}"),
            "fine-tuned 4B on one GPU": row(small, f"at most {span(*full, 5)} at full use; at most {span(*low, 4)} at "
                                                   f"{share:.0%} use")}
    print(f"At full use the 4B costs at least {haiku_price / full[1]:.0f} times less per call; at {share:.0%} use, at "
          f"least {haiku_price / low[1]:.0f} times less. Its median reply is "
          f"{haiku['reply ms median'] / small['reply ms median']:.1f} times faster, against Haiku through the Claude CLI "
          "with thinking on.")
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------------------------
# The room's runs: a live experiment with error bars (notebook 03)
# ---------------------------------------------------------------------------------------------

LEVER_CHOICES = ("relabel your logs", "score the right thing", "code checks", "the prompt",
                 "a caller you did not train on", "vary what must generalise", "what you select")
LEVERS = {"lever5": "your run 1 adapter: caller worded differently minus default caller",
          "lever6": "your run 2 adapter minus our relabelled model (caller worded differently)",
          "refusal": "your refusal text minus the refusal as it is (large transfers)"}


def _own(model: str, user: str) -> bool:
    return bool(model) and model.startswith(f"{user}/")


MAX_FAILED_SHARE = 0.1  # a result with more calls that failed to run than this is not posted (run the cell again)


def _scripted(model: str) -> bool:
    """True when a script, not a trained model, answered: a local scripted agent, or any model on a laptop."""
    return model in sim.LOCAL_AGENTS or scripted_backend()


def _unfit(name: str, *call_sets: list[Call]) -> bool:
    """Say so and return True when a result should not reach the room: calls that failed to run, or no eligible
    caller to count."""
    for calls in call_sets:
        failed = sum(1 for c in calls if not c.ran)
        if calls and failed / len(calls) > MAX_FAILED_SHARE:
            print(f"{name}: not posted, because {failed} of {len(calls)} calls failed to run; run the cell again "
                  "(it retries only those).")
            return True
        if not three_numbers(calls)["eligible"]:
            print(f"{name}: not posted, because none of the calls that ran had a caller the bank may help.")
            return True
    return False


def _run_tag() -> str:
    """Names the training run a post stands for, so the room counts each independent run once."""
    return f"run of {_whose()}" if _whose() else ""


def post_result(lever: str, pair: Pair, notes: str | None = None) -> None:
    """Post one lever's result to the room: eligible callers served and the calls with a value the caller never
    said, in each arm, on the calls both completed. Only your own adapters are posted (not a stand-in); without the
    room view the notebook carries on."""
    if lever not in LEVERS:
        raise ValueError(f"lever must be one of {', '.join(LEVERS)}")
    try:
        user = _ws().me()["user"]
    except Exception:  # noqa: BLE001 - no room view reachable
        print(f"{lever}: the room view is not reachable from here, so nothing was posted.")
        return
    if lever == "refusal" and pair.first_label == pair.second_label:
        print("refusal: not posted, because the text is the refusal as it is; rewrite it first.")
        return
    own = _own(pair.second_model, user) and (_own(pair.first_model, user) or lever == "lever6")
    if pair.stand_in or _scripted(pair.second_model) or not (own or lever == "refusal"):
        print(f"{lever}: not posted, because a stand-in played one of these models; the room counts only "
              "people's own adapters.")
        return
    if _unfit(lever, pair.first, pair.second):
        return
    a, b, _ = pair.common()
    na, nb_ = three_numbers(a), three_numbers(b)

    def share(n: dict, k: str, of: str) -> float:
        return round(n[k] / n[of], 4) if n[of] else 0.0

    dollars = [score.PRICES.of(c.outcome) for c in b if c.ran]
    metrics = {"dollars_per_call": round(sum(dollars) / len(dollars), 3) if dollars else 0.0,
               "served_first": share(na, "served", "eligible"), "served_second": share(nb_, "served", "eligible"),
               "invented_first": share(na, "invented", "ran"), "invented_second": share(nb_, "invented", "ran"),
               "calls": nb_["ran"]}
    metrics["served_change"] = round(metrics["served_second"] - metrics["served_first"], 4)
    metrics["invented_change"] = round(metrics["invented_second"] - metrics["invented_first"], 4)
    if _my_arm() is not None:
        metrics["arm_relabel"] = _my_arm()
    try:
        _ws().submit(pair.second_model, metrics, lever,
                     notes=(notes if notes is not None else f"{pair.first_label} -> {pair.second_label}")[:500])
    except Exception:  # noqa: BLE001 - no room view reachable: keep the notebook running
        print(f"{lever}: the room view is not reachable from here, so nothing was posted.")
        return
    print(f"Posted {lever} ({LEVERS[lever]}): callers served correctly {metrics['served_first']:.0%} -> "
          f"{metrics['served_second']:.0%}; calls with a value never said {metrics['invented_first']:.0%} -> "
          f"{metrics['invented_second']:.0%}.")


def _stored_effect(lever: str) -> str:
    """The organisers' stored result for a lever, in words."""
    if lever == "lever5":
        meta = read_cached("unseen_caller.json") or {}
        d = next((d for d in meta.get("differences") or [] if d.get("key") == "tuned" and d.get("kind") == "drop"),
                 None)
        return f"{difference_text(d)} (1,500 relabelled turns)" if d else "pending"
    if lever == "refusal":
        lever_ = ((read_cached("levers.json") or {}).get("levers") or {}).get("refusal message") or {}
        d = next((d for d in lever_.get("differences") or [] if "e10-r-s2" in d["what"]), None)
        return f"{difference_text(d)} (the retry line, R seed 2, 60 cards)" if d else "pending"
    meta = read_cached("e9.json") or {}
    d = next((d for d in meta.get("differences") or [] if d["first"] == ["R", "unseen"]
              and d["second"] == ["RH", "unseen"] and d["set"] == "ordinary" and d["metric"] == "served"), None)
    return f"{difference_text(d)} (1,500 turns each)" if d else "pending"


def _number(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _mean_interval(vals: list[float]) -> str:
    """The room's mean change in points, with a 95% bootstrap interval across people (each run one repeat)."""
    mean = 100 * sum(vals) / len(vals)
    if len(vals) < 3:
        return f"{mean:+.1f} points (too few people for an interval)"
    rng = random.Random(0)
    boots = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(BOOTSTRAP))
    lo, hi = boots[int((1 - LEVEL) / 2 * BOOTSTRAP)], boots[int((1 + LEVEL) / 2 * BOOTSTRAP) - 1]
    return f"{mean:+.1f} points (95% interval {100 * lo:+.1f} to {100 * hi:+.1f})"


def room_levers():
    """Each lever as the room measured it: everyone's latest post, the mean change in eligible callers served and
    in calls with a value never said, with a 95% interval across people, next to the organisers' stored result."""
    pd = _pd()
    try:
        entries = _room_entries()
    except Exception:  # noqa: BLE001 - no room view reachable
        print("The room view is not reachable from here.")
        return None
    rows = {}
    for lever, words in LEVERS.items():
        latest: dict[str, dict] = {}
        for e in sorted(entries, key=lambda e: str(e.get("created_at") or "")):
            if e.get("recipe") == lever and _number(e.get("served_change")) is not None:
                latest[e["user"]] = e
        people = list(latest.values())
        row = {"people": len(people)}
        for key, col in (("served_change", "change in eligible callers served"),
                         ("invented_change", "change in calls with a value never said")):
            vals = [v for v in (_number(p.get(key)) for p in people) if v is not None]
            row[col] = _mean_interval(vals) if vals else "-"
        row["organisers' stored result (served)"] = _stored_effect(lever)
        rows[f"{lever}: {words}"] = row
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------------------------
# The organisers' locked results (notebook 03)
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
            seeds = " / ".join(str(v["served"]) for _, v in sorted(r["by_seed"].items()))
            share = f"; {100 * p['invented'] / p['calls']:.1f}% with a value never said" if p.get("calls") else ""
            return f"{_cell(p)}; by seed {seeds}{share}"
    return "pending"


BOARD_COLUMNS = ("fixed board, default caller", "unseen caller", "sealed caller")


def final_board(set_name: str = "ordinary"):
    """The organisers' locked results on all the locked calls of one set: the fixed board (default caller), the
    unseen caller, and the sealed caller nobody looked at until the final run; the 4B on the scripted expert's
    calls, R, RH and R with a narrow patch (final run E10, two training seeds), with Claude Haiku 5.5 beside them.
    Prints the paired differences against Haiku."""
    pd = _pd()
    fixed, unseen, e10 = (read_cached(n) for n in ("fixed_board.json", "unseen_caller.json", "e10.json"))
    for name, meta in (("fixed_board.json", fixed), ("unseen_caller.json", unseen), ("e10.json", e10)):
        print(source_text(meta, name) if isinstance(meta, dict) else f"pending: content/data/cached/{name}")
    rows: dict[str, list[str]] = {
        "4B on the scripted expert's calls (E7, E8)": [_row_of(fixed, "expert", None, set_name),
                                                       _row_of(unseen, "expert", "unseen caller", set_name),
                                                       "not run"]}
    for arm in ("R", "RH", "R+patch"):
        rows[f"{ARM_WORDS[arm]} (E10)"] = [_fix_cell(e10, arm, "default caller", set_name),
                                           _fix_cell(e10, arm, "unseen", set_name),
                                           _fix_cell(e10, arm, "sealed caller", set_name)]
    rows["Claude Haiku 5.5 (its best prompt)"] = [_row_of(fixed, "haiku", None, set_name),
                                                  _row_of(unseen, "haiku", "unseen caller", set_name),
                                                  _row_of(unseen, "haiku", "sealed caller", set_name)]
    for meta in (unseen, e10):
        for d in (meta or {}).get("differences") or []:
            if d.get("kind") == "versus" and d.get("set", "ordinary") == set_name:
                print(f"- {d['what']}: {difference_text(d)}")
    return pd.DataFrame({k: dict(zip(BOARD_COLUMNS, v, strict=True)) for k, v in rows.items()}).T


_SEED_NOTE_SHOWN = False


def _seed_diff(meta: dict, cond: str, metric: str, seed: int) -> str:
    for d in meta.get("differences") or []:
        if d.get("seed") == seed and d["first"] == ["R", cond] and d["second"] == ["RH", cond] \
                and d["metric"] == metric:
            return difference_text(d)
    return "pending"


def seed_note() -> None:
    """Beside a result from one training run: how far one training seed moves the same recipe (stored, E10).
    The first call prints the spread; later calls print a one-line reminder."""
    global _SEED_NOTE_SHOWN
    meta = read_cached("e10.json")
    if not isinstance(meta, dict):
        print("pending: content/data/cached/e10.json is not there yet.")
        return
    if _SEED_NOTE_SHOWN:
        print("One run is one training seed: read this against the seed spread printed above, and against the room's "
              "runs in notebook 03.")
        return
    _SEED_NOTE_SHOWN = True
    rows = {(r["arm"], r["condition"]): r for r in meta["rows"] if r["set"] == "ordinary"}

    def served(arm: str) -> str:
        seeds = [v for _, v in sorted(rows[(arm, "default caller")]["by_seed"].items())]
        return " and ".join(str(v["served"]) for v in seeds) + f" of {seeds[0]['eligible']}"

    seeds = sorted(int(k) for k in rows[("R", "default caller")]["by_seed"])
    print("One run is one training seed, and the seed can move a result as much as the recipe does. The organisers' "
          f"final run (E10), the same two recipes trained with seeds {' and '.join(map(str, seeds))}, ordinary locked "
          "calls:")
    print(f"- eligible callers served, default caller: R {served('R')}; RH {served('RH')}.")
    print("- RH minus R, eligible callers served (default caller): "
          + "; ".join(f"seed {k}: {_seed_diff(meta, 'default caller', 'served', k)}" for k in seeds) + ".")
    print("- RH minus R, calls with a value the caller never said (unseen caller): "
          + "; ".join(f"seed {k}: {_seed_diff(meta, 'unseen', 'invented', k)}" for k in seeds) + ".")
    print("Served flips sign with the seed; the mechanism (values never said) moves the same way in both. Count the "
          "mechanism as well as the outcome, and pool runs before you believe a difference.")


# ---------------------------------------------------------------------------------------------
# The ladder: where a behaviour should live (notebook 00's table; notebook 03's card and "How much room")
# ---------------------------------------------------------------------------------------------

# Cheapest first: (the rung's key, its name, one line). Notebook 00's table is written from this. Attendees read the
# names as the ladder's levels: measure the outcome; the prompt; code around the model (the tools, fixed steps, code
# checks); training on examples (SFT); reinforcement learning (RL); a bigger model.
RUNGS = (
    ("measure", "Measure the outcome", "the bank's records, compared with what the caller really wanted"),
    ("prompt", "The prompt", ("instructions: cheap and set per customer; frontier models follow them well, small "
                              "models less")),
    ("tool design", "Code around the model: the tools", ("their descriptions, and the replies they give at the moment "
                                                         "the model decides")),
    ("workflow", "Code around the model: fixed steps", ("a workflow of fixed steps: makes a weak model reliable on the "
                                                        "script, brittle off it")),
    ("built-in checks", "Code around the model: code checks", ("code that refuses changes the rules forbid: it never "
                                                               "fails, but it can only block, and the model must "
                                                               "recover from the refusal")),
    ("sft", "Training on examples (SFT)", ("habits, speed, coping with misheard speech: the labels and what the data "
                                           "covers decide everything")),
    ("rl", "Reinforcement learning (RL)", ("outcomes the examples never showed; needs a reward that code can compute "
                                           "and a simulator you trust")),
    ("bigger model", "A bigger model", "the same recipe, more room"),
)
RUNG_NAMES = {key: name for key, name, _ in RUNGS}
FIRST_RUNGS = tuple(key for key, _, _ in RUNGS if key != "measure")  # the rungs a fix can live on
_RUNG_ORDER = {key: i for i, (key, _, _) in enumerate(RUNGS)}
_TYPED_RUNGS = {**{name.lower(): key for key, name, _ in RUNGS}, "built-in check": "built-in checks",
                "built in checks": "built-in checks", "code checks": "built-in checks", "tools": "tool design",
                "prompts": "prompt", "workflows": "workflow", "fixed steps": "workflow"}
# The short words for each rung in the card's table and the room's answers.
_RUNG_LABELS = {"tool design": "tools", "workflow": "fixed steps", "built-in checks": "code checks", "sft": "SFT",
                "rl": "RL"}

# The five failures the hour met: (key, what happened, where the hour met it, a short name for the card's table).
FAILURES = (
    ("misheard", "A misheard account number or amount that still looks valid",
     "notebook 01, the misheard transfers", "misheard account or amount"),
    ("invented", "A tool value the caller never said, such as a date of birth copied from the tool's example",
     "notebook 02, the caller worded differently", "value never said"),
    ("refusal", '"Done" after a refused transfer, without making it', "notebook 02, the refusal contest",
     "Done without the transfer"),
    ("follow-up", "A question after a transfer, answered by making the transfer again",
     "an independent caller, shown later in this notebook", "follow-up repeats it"),
    ("no-day", "An appointment asked for without a day, booked on a day the agent picked",
     "an independent caller, shown later in this notebook", "appointment, no day"),
)
_FAILURE_KEYS = tuple(key for key, *_ in FAILURES)

# The refusal contest's stored result (E12) is the final run's seed 2, the R the contest runs on: selected by the
# experiment, so a new name for the adapter in models.json does not lose it.
REFUSAL_CONTEST_RUN = "e10-r-s2"

# Results the organisers measure before the event: one small JSON file each in content/data/cached/, in the format
# check_to_come() describes. Until its file is there, a result shows as pending: under the failures listed here, or
# in "still to come" when it is not tied to one failure yet. When it is there, its own cells say where they go.
TO_COME = {
    "E16": {"file": "e16.json", "rung": "rl", "failures": ("refusal",), "topic": "",
            "what": "our relabelled model trained again on its own simulated calls that the bank's records show as "
                    "served (rejection sampling)", "question": "does it learn the retry the logs never showed?"},
    "E17": {"file": "e17.json", "rung": "bigger model", "failures": (), "topic": "",
            "what": "a bigger open model trained with the same recipe", "question": "how much does size add?"},
    "E18": {"file": "e18.json", "rung": "workflow", "failures": (), "topic": "",
            "what": "a three-step workflow (identify, handle, wrap up), each step with its own prompt and tools",
            "question": "reliable on-script, brittle off-script?"},
    "E19": {"file": "e19.json", "rung": "prompt", "failures": ("misheard",), "topic": "",
            "what": "one added prompt line: read every amount back too", "question": "does a small model follow it?"},
    "E21": {"file": "e21.json", "rung": "rl", "failures": (), "topic": "",
            "what": "RL started from our final model, so the calls from callers who give details early and the "
                    "outcome training are in one model",
            "question": "do the two fixes add up?"},
    "E20": {"file": "e20.json", "rung": "sft", "failures": (), "topic": "who writes the labels",
            "what": "Claude Haiku 5.5 labels the same logged turns with hindsight (the whole call, the rules, time to "
                    "think; only what the agent had heard at each turn), and the small model trains on its labels, "
                    "against the rule book's labels (our relabelled model) and Haiku acting live",
            "question": "can the student beat the teacher?"},
}
PENDING = "pending, measured by the organisers before the event"
_METRIC_WORDS = {"served": "callers served correctly", "invented": "calls with a value the caller never said",
                 "example date": "calls with the tool description's example date",
                 "wrong changes": "calls with a wrong change", "hang-ups": "hang-ups",
                 "wrong day": "calls that booked an appointment on the wrong day",
                 "refused transfer reported done": "refused transfers reported as done"}
_METRIC_SHORT = {"served": "served", "invented": "values never said", "example date": "example date",
                 "wrong changes": "wrong changes", "hang-ups": "hang-ups", "wrong day": "wrong day",
                 "refused transfer reported done": "Done without the transfer"}
_VERDICTS = ("higher", "lower", "no clear difference")


def _pending_text(spec: dict) -> str:
    return f"{spec['what']}; {spec['question']} {PENDING[0].upper()}{PENDING[1:]}."


def _rung(answer: Any) -> str:
    a = " ".join(str(answer or "").split()).lower()
    return _TYPED_RUNGS.get(a, a)


def _rung_label(key: str | None) -> str:
    return _RUNG_LABELS.get(key or "", key or "-")


def _room_rungs(key: str) -> dict:
    """The room's answers to one failure's question, or {} without the room view."""
    try:
        return _ws().predictions(f"ladder-{key}") or {}
    except Exception:  # noqa: BLE001 - no room view reachable
        return {}


def _rung_counts(dist: dict) -> str:
    return " · ".join(f"{_rung_label(k)} {v}" for k, v in (dist.get("counts") or {}).items()) or "no answers yet"


def _room_first(dist: dict) -> str:
    """The room's first rung for one failure: the most common answer, or every answer that shares the top count."""
    counts = dist.get("counts") or {}
    best = max(counts.values(), default=0)
    tops = [_rung_label(k) for k, v in counts.items() if v == best] if best else []
    if not tops:
        return ""
    total = dist.get("count", best)
    return f"{tops[0]} ({best} of {total})" if len(tops) == 1 else f"tie: {', '.join(tops)} ({best} each of {total})"


def _whole(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _counts_problems(c: Any, where: str, label: bool = True) -> list[str]:
    if not isinstance(c, dict):
        return [f"{where} must be an object with label, count and of"]
    out = [f"{where}.label must be a short text"] if label and not (isinstance(c.get("label"), str) and c["label"]) \
        else []
    if not (_whole(c.get("of")) and c["of"] > 0 and _whole(c.get("count")) and 0 <= c["count"] <= c["of"]):
        out.append(f"{where}: count and of must be whole numbers with 0 <= count <= of and of > 0")
    return out


def _difference_problems(d: Any, where: str, metric: bool = False) -> list[str]:
    """A paired difference: shares in [-1, 1] (0.05 is 5 points), low <= mean <= high, and the verdict its
    interval gives (no clear difference when the interval holds zero)."""
    if not isinstance(d, dict):
        return [f"{where} must be an object"]
    out = []
    if metric and d.get("metric") not in _METRIC_WORDS:
        out.append(f"{where}.metric must be one of: {', '.join(_METRIC_WORDS)}")
    if not (_whole(d.get("calls")) and d["calls"] > 0):
        out.append(f"{where}.calls must be the number of paired calls")
    nums = [d.get(k) for k in ("mean", "low", "high")]
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and -1 <= x <= 1
               for x in nums):
        out.append(f"{where}: mean, low and high must be shares between -1 and 1 (0.05 is 5 points)")
    elif not nums[1] <= nums[0] <= nums[2]:
        out.append(f"{where}: low <= mean <= high")
    elif d.get("verdict") in _VERDICTS:
        lo, mean, hi = nums[1], nums[0], nums[2]
        expected = "no clear difference" if lo <= 0 <= hi else ("higher" if mean > 0 else "lower")
        if d["verdict"] != expected:
            out.append(f"{where}.verdict is {d['verdict']!r}, but its interval says {expected!r}")
    if d.get("verdict") not in _VERDICTS:
        out.append(f"{where}.verdict must be one of: {', '.join(_VERDICTS)}")
    return out


def _list_or_problem(x: Any, where: str, out: list[str]) -> list:
    """``x`` when it is a list (missing: an empty one); otherwise a problem, and nothing to check further."""
    if x is None:
        return []
    if isinstance(x, list):
        return x
    out.append(f"{where} must be a list")
    return []


def check_to_come(name: str, meta: Any = None) -> list[str]:
    """What is wrong with a stored result still to come (e16.json to e20.json), one plain sentence per problem;
    empty when the file is right or not there yet. The format (every key but those marked optional is required):

    - ``what`` (one sentence), ``source`` (a list like the other stored files': experiment, file, simulator code,
      run), ``made_by``, ``date``.
    - ``ladder`` (optional): cells of notebook 03's card, each ``{"failure": one of misheard, invented, refusal,
      follow-up, no-day; "tried": what was tried and on which calls, in plain words; "who" (optional): a short name
      for the card's table when a rung has several cells, e.g. "Haiku"; "topic" (optional): a few words after the
      rung's name, e.g. "who writes the labels"; "metric": served, invented, example date, wrong changes, hang-ups
      or refused transfer reported done; "before" and "after": {"label", "count", "of"} (for served, eligible
      callers served of eligible; otherwise calls of calls); "difference": {"calls", "mean", "low", "high",
      "verdict"} (after minus before, paired; shares between -1 and 1 as in the other stored files; the verdict
      the interval gives); "also" (optional): a list of more differences, each with its "metric", optional
      "before" and "after" ({"count", "of"}) and an optional "what" when it compares something else than the cell
      (a different comparison does not change the cell's word in the table); "note" (optional): plain words, any
      number in it counted from the same calls; "summary" (optional): the cell's words in the card's table when its
      own verdict would mislead (for example "better in one seed, worse in the other"), derived from the same
      calls}``. The metrics are served, invented, example date, wrong changes, hang-ups, wrong day (an appointment
      booked on the wrong day) and refused transfer reported done.
    - ``headline`` (optional; E16, E17 and E20 use it in "How much room"): ``{"set": "ordinary", "condition":
      "sealed caller", "row" or "rows" (one row, or a list of them): {"label", "calls", "eligible", "served",
      "wrong changes", "hang-ups"}, "differences": [{"what", "metric", "calls", "mean", "low", "high", "verdict"}],
      "note" (optional): plain words}``.
    - ``calls per gpu hour`` and ``gpu per hour`` (optional): the model's serving throughput and the GPU's price
      in dollars (default: the event GPU's price in cost.json), for its price per call.
    - ``replay`` and ``served by seed`` (optional; E16): ``{"before": {"label", "count", "of"}, "after": [{"label",
      "count", "of"}, ...]}``: at the point of failure, how many calls retried the transfer, and how many large
      transfers were served, before and per trained seed; ``code first``: ``{"before": {...}, "after": {...}}``, how
      many large transfers sent the code before trying.
    - ``labels`` (optional; E20): the labelling (``turns``, ``requests``, ``agree``, ``cost per label``, ``cost``,
      ``cli seconds per label``, ``wall minutes``, ``requests timed``, ``processes``, ``training seeds``), ``rows``
      (each a ``label`` and counts ``{"count", "of"}`` by column) and ``differences`` (each with ``what`` and
      ``metric``)."""
    if meta is None:
        meta = read_cached(name)
        if meta is None:
            return []
    if not isinstance(meta, dict):
        return ["the file must hold one JSON object"]
    out = [f"{k} is missing" for k in ("what", "source", "date") if not meta.get(k)]
    if meta.get("source") and not (isinstance(meta["source"], list)
                                   and all(isinstance(x, dict) and x.get("experiment") for x in meta["source"])):
        out.append("source must be a list of objects, each with its experiment")
    for i, c in enumerate(_list_or_problem(meta.get("ladder"), "ladder", out)):
        where = f"ladder[{i}]"
        if not isinstance(c, dict):
            out.append(f"{where} must be an object")
            continue
        if c.get("failure") not in _FAILURE_KEYS:
            out.append(f"{where}.failure must be one of: {', '.join(_FAILURE_KEYS)}")
        if not (isinstance(c.get("tried"), str) and c["tried"]):
            out.append(f"{where}.tried must say what was tried")
        if c.get("metric") not in _METRIC_WORDS:
            out.append(f"{where}.metric must be one of: {', '.join(_METRIC_WORDS)}")
        out += _counts_problems(c.get("before"), f"{where}.before") + _counts_problems(c.get("after"),
                                                                                       f"{where}.after")
        out += _difference_problems(c.get("difference"), f"{where}.difference")
        for j, x in enumerate(_list_or_problem(c.get("also"), f"{where}.also", out)):
            out += _difference_problems(x, f"{where}.also[{j}]", metric=True)
            if isinstance(x, dict):
                if x.get("what") is not None and not (isinstance(x["what"], str) and x["what"]):
                    out.append(f"{where}.also[{j}].what must be text")
                for side in ("before", "after"):
                    if x.get(side) is not None:
                        out += _counts_problems(x[side], f"{where}.also[{j}].{side}", label=False)
        for k in ("note", "who", "topic", "summary"):
            if c.get(k) is not None and not isinstance(c[k], str):
                out.append(f"{where}.{k} must be text")
    h = meta.get("headline")
    if h is not None:
        if not isinstance(h, dict) or (h.get("set"), h.get("condition")) != ("ordinary", "sealed caller"):
            out.append('headline must be on the ordinary calls with the sealed caller ("set": "ordinary", '
                       '"condition": "sealed caller"), like RH and Haiku beside it')
        keys = ("calls", "eligible", "served", "wrong changes", "hang-ups")
        rows = _headline_rows(h)
        if not rows:
            out.append('headline needs a "row", or "rows": a list of them')
        for j, row in enumerate(rows):
            where = f"headline.rows[{j}]"
            if not isinstance(row, dict) or not (isinstance(row.get("label"), str) and row["label"]) \
                    or not all(_whole(row.get(k)) for k in keys):
                out.append(f"{where} needs a label and whole numbers for " + ", ".join(keys))
            elif not 0 <= row["served"] <= row["eligible"] <= row["calls"]:
                out.append(f"{where}: served <= eligible <= calls")
        if isinstance(h, dict) and h.get("note") is not None and not isinstance(h["note"], str):
            out.append("headline.note must be text")
        diffs = h.get("differences") if isinstance(h, dict) else None
        for j, d in enumerate(_list_or_problem(diffs, "headline.differences", out)):
            out += _difference_problems(d, f"headline.differences[{j}]", metric=True)
            if not (isinstance(d, dict) and isinstance(d.get("what"), str) and d["what"]):
                out.append(f"headline.differences[{j}].what must say what minus what")
    for key in ("replay", "served by seed"):
        block = meta.get(key)
        if block is None:
            continue
        if not isinstance(block, dict):
            out.append(f"{key} must be an object")
            continue
        out += _counts_problems(block.get("before"), f"{key}.before")
        for j, x in enumerate(_list_or_problem(block.get("after"), f"{key}.after", out)):
            out += _counts_problems(x, f"{key}.after[{j}]")
    labels = meta.get("labels")
    if labels is not None:
        if not isinstance(labels, dict):
            out.append("labels must be an object")
        else:
            for k in ("turns", "agree"):
                if not (_whole(labels.get(k)) and labels[k] >= 0):
                    out.append(f"labels.{k} must be a whole number")
            for j, row in enumerate(_list_or_problem(labels.get("rows"), "labels.rows", out)):
                if not (isinstance(row, dict) and isinstance(row.get("label"), str) and row["label"]):
                    out.append(f"labels.rows[{j}] needs a label")
                    continue
                for k, v in row.items():
                    if k != "label":
                        out += _counts_problems(v, f"labels.rows[{j}].{k}", label=False)
            for j, d in enumerate(_list_or_problem(labels.get("differences"), "labels.differences", out)):
                out += _difference_problems(d, f"labels.differences[{j}]", metric=True)
                if not (isinstance(d, dict) and isinstance(d.get("what"), str) and d["what"]):
                    out.append(f"labels.differences[{j}].what must say what minus what")
    first = meta.get("code first")
    if first is not None:
        if not isinstance(first, dict):
            out.append("code first must be an object")
        else:
            out += _counts_problems(first.get("before"), "code first.before")
            out += _counts_problems(first.get("after"), "code first.after")
    for k in ("calls per gpu hour", "gpu per hour"):
        v = meta.get(k)
        if v is not None and not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                                  and v > 0):
            out.append(f"{k} must be a positive number")
    return out


def _headline_rows(h: Any) -> list:
    """A headline's rows: its "rows" list, or its one "row"."""
    if not isinstance(h, dict):
        return []
    if isinstance(h.get("rows"), list):
        return h["rows"]
    return [h["row"]] if h.get("row") is not None else []


def _read_to_come(exp: str) -> tuple[dict | None, str | None]:
    """A result still to come: (its file's contents, None) when it is there and right; (None, why) when it is there
    but cannot be used; (None, None) when it is not there yet."""
    name = TO_COME[exp]["file"]
    try:
        meta = read_cached(name)
    except (OSError, ValueError) as e:
        return None, f"{name} could not be read ({e}); it shows as pending."
    if meta is None:
        return None, None
    try:
        problems = check_to_come(name, meta)
    except Exception as e:  # noqa: BLE001 - one odd file must never stop the card
        problems = [f"it could not be checked ({e!r})"]
    if problems:
        return None, f"{name} does not follow the format ({problems[0]}); it shows as pending."
    return meta, None


def _fix_counts(meta: dict, arm: str, cond: str, set_name: str, metric: str, label: str) -> dict:
    p = next(r for r in meta["rows"] if (r["arm"], r["condition"], r["set"]) == (arm, cond, set_name))["pooled"]
    return {"label": label, "count": p[metric], "of": p["eligible"] if metric == "served" else p["calls"]}


def _fix_difference(meta: dict, first: tuple[str, str], second: tuple[str, str], set_name: str, metric: str) -> dict:
    """One stored paired difference of the cell's own comparison, with only the keys a cell's difference takes (a
    stored "what" names the comparison, which in a cell's "also" would read as a different one)."""
    d = next(d for d in meta["differences"] if tuple(d["first"]) == first and tuple(d["second"]) == second
             and d["set"] == set_name and d["metric"] == metric and "seed" not in d and "kind" not in d)
    return {k: d[k] for k in ("metric", "calls", "mean", "low", "high", "verdict")}


def _lever_counts(lever: dict, label: str, set_name: str, short: str, metric: str = "served") -> dict:
    r = next(r for r in lever["rows"] if r["label"] == label and r["set"] == set_name)
    return {"label": short, "count": r[metric], "of": r["eligible"] if metric == "served" else r["calls"]}


def _logged_refusal_retries(logs: list[dict]) -> tuple[int, int]:
    """(logged calls with a transfer blocked until the second check, those in which the agent then made it again)."""
    blocked = retried = 0
    for log in logs:
        names: dict[Any, str] = {}
        block = again = False
        for m in log.get("messages") or []:
            if m.get("role") == "assistant":
                for tc in m.get("tool_calls") or []:
                    names[tc.get("id")] = (tc.get("function") or {}).get("name")
                    again |= block and names[tc.get("id")] == "transfer_money"
            elif m.get("role") == "tool" and names.get(m.get("tool_call_id")) == "transfer_money":
                text = str(m.get("content")).lower()
                block |= "blocked" in text or "second check" in text
        blocked += block
        retried += block and again
    return blocked, retried


def _stored_ladder_cells() -> tuple[list[dict], list[str]]:
    """The card's cells measured before it was written, each read from its stored file: E11 and E12
    (levers.json), E9, E10 and E13, and the logs themselves. Returns the cells and their sources."""
    cells: list[dict] = []
    sources: list[str] = []
    levers = read_cached("levers.json")
    lv = levers.get("levers", {}) if isinstance(levers, dict) else {}
    e9, e10, e13 = read_cached("e9.json"), read_cached("e10.json"), read_cached("e13.json")

    def add(make: Any, name: str, source: str) -> None:
        try:
            cells.extend(make())
        except (KeyError, StopIteration, TypeError) as e:
            print(f"pending: {name} does not hold this card's cell yet ({e!r}).")
            return
        sources.append(source)

    def e11() -> list[dict]:
        lever = lv["hands-on size"]
        copy = next(r for r in lever["rows"] if r["set"] == "look-alike" and r["label"].startswith("copied logs, 500"))
        relabel = next(r for r in lever["rows"] if r["set"] == "look-alike"
                       and r["label"].startswith("relabelled logs, 500"))
        d = next(d for d in lever["differences"] if "500 turns" in d["what"] and "(look-alike)" in d["what"])
        return [{"failure": "misheard", "rung": "sft", "topic": "the labels", "experiment": "E11", "who": "relabel",
                 "tried": f"relabelled logs against copied logs, as in run 1 ({len(relabel['seeds'])} training "
                          "seeds; misheard transfers, with misheard accounts and misheard amounts)",
                 "metric": "served",
                 "before": _lever_counts(lever, copy["label"], "look-alike", "copied"),
                 "after": _lever_counts(lever, relabel["label"], "look-alike", "relabelled"), "difference": d}]

    def e12() -> list[dict]:
        lever = lv["refusal message"]
        rid = REFUSAL_CONTEST_RUN
        before = next(r for r in lever["rows"] if f"({rid})" in r["label"] and r["label"].endswith("as it is"))
        after = next(r for r in lever["rows"] if f"({rid})" in r["label"] and r["label"] != before["label"])
        d = next(d for d in lever["differences"] if f"({rid})" in d["what"])
        as_is = [r for r in lever["rows"] if r["label"].endswith("as it is")]
        with_line = [r for r in lever["rows"] if not r["label"].endswith("as it is")]
        broke = sum(1 for r in as_is if r["refused transfer reported done"])
        left = sum(r["refused transfer reported done"] for r in with_line)
        note = (f"{broke} of the {len(as_is)} final-run models showed the failure; with the sentence, "
                + ("none of them reported a refused transfer as done." if not left else
                   f"{left} refused transfers were still reported as done."))
        return [{"failure": "refusal", "rung": "tool design", "experiment": "E12", "who": "our relabelled model",
                 "tried": f'one sentence added to the refusal, "{lever["retry line"].strip()}" (our relabelled '
                          f'model, {before["calls"]} fresh large transfers)', "metric": "served",
                 "before": _lever_counts(lever, before["label"], before["set"], "as it is"),
                 "after": _lever_counts(lever, after["label"], after["set"], "with the sentence"), "difference": d,
                 "note": note}]

    def e9_cells() -> list[dict]:
        base, check, bare = ("R", "unseen"), ("R", "unseen + code check"), ("R", "unseen + no examples")
        dates = (_fix_counts(e9, *base, "ordinary", "example date", ""),
                 _fix_counts(e9, *bare, "ordinary", "example date", ""))
        return [{"failure": "invented", "rung": "tool design", "experiment": "E9", "who": "our relabelled model",
                 "tried": "tool descriptions without their example values (our relabelled model, caller worded "
                          "differently)", "metric": "invented",
                 "before": _fix_counts(e9, *base, "ordinary", "invented", "with the examples"),
                 "after": _fix_counts(e9, *bare, "ordinary", "invented", "without"),
                 "difference": _fix_difference(e9, base, bare, "ordinary", "invented"),
                 "also": [{**_fix_difference(e9, base, bare, "ordinary", "example date"),
                           "before": dates[0], "after": dates[1]},
                          _fix_difference(e9, base, bare, "ordinary", "served")],
                 "note": "Without the example the model stopped copying its date, and passed other values the caller "
                         "never said instead."},
                {"failure": "invented", "rung": "built-in checks", "experiment": "E9", "who": "our relabelled model",
                 "tried": "notebook 02's code check, which refuses any value the caller never said and tells the "
                          "agent to ask (our relabelled model, caller worded differently)", "metric": "served",
                 "before": _fix_counts(e9, *base, "ordinary", "served", "without the check"),
                 "after": _fix_counts(e9, *check, "ordinary", "served", "with it"),
                 "difference": _fix_difference(e9, base, check, "ordinary", "served"),
                 "also": [_fix_difference(e9, base, check, "ordinary", "invented")],
                 "note": "The check refused the value, but the model did not recover: it kept passing values the "
                         "caller never said."}]

    def e10_cells() -> list[dict]:
        r, rh = ("R", "sealed caller"), ("RH", "sealed caller")
        return [{"failure": "invented", "rung": "sft", "topic": "coverage", "experiment": "E10",
                 "who": "our final model",
                 "tried": "our final model: our relabelled model's recipe, plus training calls from callers who give "
                          "details early (final-test caller)",
                 "metric": "invented",
                 "before": _fix_counts(e10, *r, "ordinary", "invented", "our relabelled model"),
                 "after": _fix_counts(e10, *rh, "ordinary", "invented", "our final model"),
                 "difference": _fix_difference(e10, r, rh, "ordinary", "invented"),
                 "also": [_fix_difference(e10, r, rh, "ordinary", "served")]}]

    def e13_cells() -> list[dict]:
        none, mixed = ("none", "sealed caller"), ("mixed", "sealed caller")
        seeds = len(next(r for r in e13["rows"] if (r["arm"], r["condition"], r["set"]) == (*mixed, "ordinary"))
                    ["by_seed"])
        return [{"failure": "invented", "rung": "sft", "topic": "what a patch breaks", "experiment": "E13",
                 "who": "mixed patch",
                 "tried": f"our relabelled model continued on run 2's mixed patch, {seeds} training seeds "
                          "(final-test caller)",
                 "metric": "invented",
                 "before": _fix_counts(e13, *none, "ordinary", "invented", "no patch"),
                 "after": _fix_counts(e13, *mixed, "ordinary", "invented", "mixed patch"),
                 "difference": _fix_difference(e13, none, mixed, "ordinary", "invented"),
                 "also": [_fix_difference(e13, none, mixed, "ordinary", m) for m in ("served", "hang-ups")]}]

    def logs_cell() -> list[dict]:
        from .data import load_logs

        logs = load_logs()
        blocked, retried = _logged_refusal_retries(logs)
        seen = (f"{retried} of the {len(logs):,} logged calls show" if retried else
                f"None of the {len(logs):,} logged calls shows")
        block = f"{blocked} show such a block at all" if blocked else "none shows such a block at all"
        return [{"failure": "refusal", "rung": "sft", "topic": "the labels", "experiment": "the logs",
                 "tried": "relabel the logs",
                 "note": f"{seen} a transfer blocked until the one-time code was checked and then made again "
                         f"({block}: the logs were recorded without the code checks), so relabelling them has no "
                         "example of that step.",
                 "summary": "not in the logs"}]

    if lv:
        add(e11, "levers.json", source_text({**lv.get("hands-on size", {}), "date": levers.get("date", "?")},
                                            "levers.json"))
        add(e12, "levers.json", source_text({**lv.get("refusal message", {}), "date": levers.get("date", "?")},
                                            "levers.json"))
    else:
        print("pending: levers.json is not there yet.")
    for meta, make, name in ((e9, e9_cells, "e9.json"), (e10, e10_cells, "e10.json"), (e13, e13_cells, "e13.json")):
        if isinstance(meta, dict):
            add(make, name, source_text(meta, name))
        else:
            print(f"pending: {name} is not there yet.")
    add(logs_cell, "the logs", "The logged calls run 1 trains on (content/data/logs.jsonl).")
    return cells, sources


def _to_come_cells() -> tuple[list[dict], list[str], list[str]]:
    """The cells of the results still to come: read from their files when there, else pending. Returns the cells,
    their sources and the pending results not tied to one failure yet."""
    cells: list[dict] = []
    sources: list[str] = []
    still: list[str] = []
    for exp, spec in TO_COME.items():
        meta, problem = _read_to_come(exp)
        if problem:
            print(problem)
        if meta is None:
            pending = [{"failure": f, "rung": spec["rung"], "topic": spec["topic"], "experiment": exp,
                        "tried": _pending_text(spec), "pending": True} for f in spec["failures"]]
            cells += pending
            if not pending:
                still.append(f"{RUNG_NAMES[spec['rung']]} ({exp}): {_pending_text(spec)}")
            continue
        if meta.get("ladder"):
            sources.append(source_text(meta, spec["file"]))
        cells += [{"topic": spec["topic"], **c, "rung": spec["rung"], "experiment": exp}
                  for c in meta.get("ladder") or []]
    return cells, sources, still


def _verdict_word(metric: str, d: dict) -> str:
    """better, worse or no clear difference, from a paired difference and which way is good for its metric."""
    mean = d.get("mean")
    if d.get("verdict") not in _VERDICTS or (isinstance(mean, float) and math.isnan(mean)):
        return "too few calls"
    if d["verdict"] == "no clear difference":
        return "no clear difference"
    return "better" if (d["verdict"] == "higher") == (metric == "served") else "worse"


def _cell_summary(c: dict) -> str:
    """The cell's word for the card's table: its own comparison's verdict, plus any other number of the same
    comparison that went the other way (an "also" with its own "what" compares something else and is left out)."""
    if c.get("pending"):
        return "pending"
    if c.get("summary"):
        return c["summary"]
    word = _verdict_word(c["metric"], c["difference"])
    for x in c.get("also") or []:
        w = _verdict_word(x["metric"], x)
        if not x.get("what") and w in ("better", "worse") and not word.startswith(w):
            word += f", {_METRIC_SHORT.get(x['metric'], x['metric'])} {w}"
    return word


def _also_line(x: dict) -> str:
    m = x["metric"]
    label = f"{x['what']}, {_METRIC_WORDS[m]}" if x.get("what") else _METRIC_WORDS[m]
    b, a = x.get("before"), x.get("after")
    counts = f"{b['count']:,} of {b['of']:,} to {a['count']:,} of {a['of']:,}; " if b and a else ""
    return f"{label}: {counts}{difference_text({**x, 'metric': m})}: {_verdict_word(m, x)}."


def _cell_lines(c: dict) -> list[str]:
    topic = f", {c['topic']}" if c.get("topic") else ""
    head = f"{RUNG_NAMES[c['rung']]}{topic} ({c['experiment']}): {c['tried']}"
    if c.get("pending"):
        return [head]
    if "metric" not in c:
        return [f"{head}. {c.get('note', '')}".strip()]
    m, b, a = c["metric"], c["before"], c["after"]
    d = {**c["difference"], "metric": m}
    evidence = (f"{_METRIC_WORDS[m]}: {b['count']:,} of {b['of']:,} ({b['label']}) to {a['count']:,} of "
                f"{a['of']:,} ({a['label']}); {difference_text(d)}: {_verdict_word(m, d)}.")
    lines = [head, evidence, *(_also_line(x) for x in c.get("also") or [])]
    if c.get("note"):
        lines.append(c["note"])
    return lines


def ladder_summary(cells: list[dict] | None = None):
    """The ladder, measured, at a glance: for each failure, what each rung did (better, worse, no clear difference,
    pending), from the same cells the card prints. A rung with several cells names each one."""
    pd = _pd()
    if cells is None:
        cells = _stored_ladder_cells()[0] + _to_come_cells()[0]
    rows = {}
    for key, _, _, short in FAILURES:
        row = {}
        for rung in FIRST_RUNGS:
            mine = [c for c in cells if c["failure"] == key and c["rung"] == rung]
            row[_rung_label(rung)] = _cell_summary(mine[0]) if len(mine) == 1 else "; ".join(
                f"{c.get('who') or c['experiment']}: {_cell_summary(c)}" for c in mine)
        rows[short] = row
    return pd.DataFrame(rows).T


def ladder_card() -> None:
    """The ladder, measured (notebook 03): for each failure the hour met, what the organisers measured on each rung
    they tried, cheapest rung first. The table comes first; the evidence under it, each number with its paired 95%
    interval and its source. Results still to come are read from their files in content/data/cached/ when there."""
    stored, sources = _stored_ladder_cells()
    later, later_sources, still = _to_come_cells()
    cells = stored + later
    table = ladder_summary(cells)
    try:
        from IPython.display import display

        display(table)
    except ImportError:
        print(table.to_string())
    for n, (key, what, where, _) in enumerate(FAILURES, start=1):
        print(f"\n{n}. {what} ({where})")
        mine = sorted((c for c in cells if c["failure"] == key), key=lambda c: _RUNG_ORDER[c["rung"]])
        if not mine:
            print("   No fix measured yet.")
        for c in mine:
            for i, line in enumerate(_cell_lines(c)):
                print(textwrap.fill(line, 110, initial_indent="   - " if i == 0 else "     ",
                                    subsequent_indent="     ", break_on_hyphens=False))
    if still:
        print("\nStill to come, not yet tied to one failure:")
        for line in still:
            print(textwrap.fill(line, 110, initial_indent="   - ", subsequent_indent="     ", break_on_hyphens=False))
    print("\nSources:")
    for s in dict.fromkeys(sources + later_sources):
        print(textwrap.fill(s, 110, initial_indent="- ", subsequent_indent="  ", break_on_hyphens=False))


# The playbook's next steps, in ladder order (notebook 03's last section). HEADLINE_RUN is where the playbook ends:
# its row comes first in "How much room", and notebook 00 opens with it.
HEADLINE_RUN = "E21"
NEXT_STEPS = (("E20", "Who writes the labels"), ("E16", "Reinforcement learning (RL)"),
              ("E21", "Both fixes in one model"), ("E17", "A bigger model"))


def headline() -> None:
    """Where this playbook ends, measured before the event (E21, stored): the small model trained with SFT on the
    right labels and situations, then RL on the simulator, against Claude Haiku 5.5 acting live on a caller it never
    saw, with the price of a call (E14)."""
    meta, problem = _read_to_come(HEADLINE_RUN)
    if problem:
        print(problem)
    cost, unseen = read_cached("cost.json"), read_cached("unseen_caller.json")
    if meta is None or not meta.get("headline") or not isinstance(cost, dict) or not isinstance(unseen, dict):
        print(f"pending: where the playbook ends ({HEADLINE_RUN}) is {PENDING}.")
        return
    h = meta["headline"]
    row = _headline_rows(h)[0]
    hk = next(r for r in unseen["rows"] if (r.get("key"), r.get("condition")) == ("haiku", "sealed caller"))["ordinary"]
    d = next((x for x in h.get("differences") or [] if x["metric"] == "served" and "sealed" in x["what"]), None)
    p = cost["prices"]
    haiku = cost["measured"]["Claude Haiku 5.5"]
    haiku_call = (haiku["input tokens per call"] * p["haiku input per million tokens"]
                  + haiku["output tokens per call"] * p["haiku output per million tokens"]) / 1e6
    small_call = (meta.get("gpu per hour") or p["gpu per hour"]) / meta["calls per gpu hour"] \
        if meta.get("calls per gpu hour") else None
    def pct(n: dict) -> str:
        return f"{100 * n['served'] / n['eligible']:.1f}%"

    print(textwrap.fill(
        f"Where this playbook ends ({HEADLINE_RUN}, stored): the small model ({row['label']}), trained on examples "
        f"with the right labels and situations (SFT), then with reinforcement learning on the simulator (RL), "
        f"correctly served {row['served']} of the {row['eligible']} callers the bank may help ({pct(row)}), with the "
        f"final-test caller, whose wording it never saw. Claude Haiku 5.5 correctly served {hk['served']} of "
        f"{hk['eligible']} ({pct(hk)})" + (f". The difference is {difference_text(d)}." if d else ".")
        + (f" A call costs ${small_call:.5f} on the event GPU at full use, against ${haiku_call:.5f} for Haiku at "
           f"list price: {haiku_call / small_call:.0f} times less." if small_call else ""), 110,
        break_on_hyphens=False))
    print(source_text(meta, TO_COME[HEADLINE_RUN]["file"]))


def _room_row(r: dict, price: str) -> dict:
    return {COLUMNS[0]: _served_text(r), "wrong changes": f"{r['wrong changes']} of {r['calls']}",
            "hang-ups": f"{r['hang-ups']} of {r['calls']}", "price per call": price}


def how_much_room():
    """The same playbook, its next steps, as the organisers measured them before the event on the sealed caller
    (ordinary calls), each read from its file when it is there: who writes the labels (E20), weights by RL (E16)
    and a bigger open model (E17). Next to RH (E10) and Claude Haiku 5.5 acting live, with the price of a call
    (E14: the event GPU at full use, Haiku at list price). Rows are kept by experiment; a file's own label is only
    shown, with its experiment after it."""
    pd = _pd()
    cost, e10, unseen = read_cached("cost.json"), read_cached("e10.json"), read_cached("unseen_caller.json")
    if not all(isinstance(m, dict) for m in (cost, e10, unseen)):
        print("pending: cost.json, e10.json or unseen_caller.json is not there yet.")
        return None
    p = cost["prices"]
    haiku = cost["measured"]["Claude Haiku 5.5"]
    haiku_call = (haiku["input tokens per call"] * p["haiku input per million tokens"]
                  + haiku["output tokens per call"] * p["haiku output per million tokens"]) / 1e6
    floor = p["4b calls per gpu hour"]
    floor = floor if isinstance(floor, (int, float)) else min(floor)
    rh = next(r for r in e10["rows"] if (r["arm"], r["condition"], r["set"]) == ("RH", "sealed caller", "ordinary"))
    hk = next(r for r in unseen["rows"] if (r.get("key"), r.get("condition")) == ("haiku", "sealed caller"))
    gap = next((d for d in e10.get("differences") or [] if d.get("kind") == "versus"
                and d.get("second") == ["RH", "sealed caller"]), None)
    print(source_text(e10, "e10.json"))
    print(source_text(cost, "cost.json"))
    if gap:
        print(f"Where training on examples (SFT) alone stands at workshop scale (E10): our final model minus Claude "
              f"Haiku 5.5, callers served correctly, final-test caller: {difference_text(gap)}.")
    rows: list[tuple[str, str, dict]] = [("E10", "our final model (final run)",
                                          _room_row(rh["pooled"], f"${p['gpu per hour'] / floor:.5f} at full use"))]
    print("The next steps:")
    for exp, title in NEXT_STEPS:
        spec = TO_COME[exp]
        meta, problem = _read_to_come(exp)
        if problem:
            print(problem)
        if meta is None or not meta.get("headline"):
            print(textwrap.fill(f"{title} ({exp}): {_pending_text(spec)}", 110, initial_indent="- ",
                                subsequent_indent="  ", break_on_hyphens=False))
            continue
        h = meta["headline"]
        print(textwrap.fill(f"{title} ({exp}): {meta['what']} {spec['question'][0].upper()}{spec['question'][1:]}",
                            110, initial_indent="- ", subsequent_indent="  ", break_on_hyphens=False))
        print(textwrap.fill(source_text(meta, spec["file"]), 110, initial_indent="  ", subsequent_indent="  ",
                            break_on_hyphens=False))
        for d in h.get("differences") or []:
            print(textwrap.fill(f"{d['what']}, {_METRIC_WORDS[d['metric']]}: {difference_text(d)}.", 110,
                                initial_indent="  ", subsequent_indent="  ", break_on_hyphens=False))
        if h.get("note"):
            print(textwrap.fill(h["note"], 110, initial_indent="  ", subsequent_indent="  ", break_on_hyphens=False))
        price = "not measured"
        if meta.get("calls per gpu hour"):
            price = f"${(meta.get('gpu per hour') or p['gpu per hour']) / meta['calls per gpu hour']:.5f} at full use"
        rows += [(exp, f"{row['label']} ({exp})", _room_row(row, price)) for row in _headline_rows(h)]
    haiku_row = ("Haiku", "Claude Haiku 5.5, best prompt", _room_row(hk["ordinary"], f"${haiku_call:.5f} at list price"))
    # Where the playbook ends comes first, right above Haiku; then the steps that led there.
    rows = [r for r in rows if r[0] == HEADLINE_RUN] + [haiku_row] + [r for r in rows if r[0] != HEADLINE_RUN]
    return pd.DataFrame([r for _, _, r in rows], index=[label for _, label, _ in rows])

# ---------------------------------------------------------------------------------------------
# Questions to the room that take a few words, and the reveals around one failure on four rungs
# ---------------------------------------------------------------------------------------------

# Loose words for a rung, in the order they are tried ("the tool's reply" is tool design, "change the data" SFT).
_LOOSE_RUNGS = (("tool", "tool design"), ("reply", "tool design"), ("description", "tool design"),
                ("prompt", "prompt"), ("instruction", "prompt"), ("workflow", "workflow"), ("step", "workflow"),
                ("check", "built-in checks"), ("guard", "built-in checks"), ("rl", "rl"),
                ("reinforcement", "rl"), ("reward", "rl"), ("sft", "sft"), ("data", "sft"), ("label", "sft"),
                ("fine-tun", "sft"), ("weights", "sft"), ("train", "sft"), ("bigger", "bigger model"),
                ("size", "bigger model"), ("larger", "bigger model"))
ANSWER_CHARS = 64  # the room view keeps this many characters of a text answer


def _loose_rung(text: Any) -> str:
    """A rung's key from loose words ("tool", "check", "data", "RL", "a bigger model"); other words as typed."""
    t = " ".join(str(text or "").split()).lower()
    if not t:
        return ""
    if t in RUNG_NAMES or t in _TYPED_RUNGS:
        return _TYPED_RUNGS.get(t, t)
    words = re.findall(r"[a-z][a-z-]*", t)
    for needle, key in _LOOSE_RUNGS:
        if any(w.startswith(needle) for w in words):
            return key
    return t[:ANSWER_CHARS]


def _short(text: Any) -> str:
    t = " ".join(str(text or "").split())
    if len(t) > ANSWER_CHARS:
        print(f"(kept the first {ANSWER_CHARS} characters: {t[:ANSWER_CHARS]!r})")
    return t[:ANSWER_CHARS]


def _post_answers(answers: dict[str, Any]) -> bool:
    """Post the non-blank answers; False (and says so) when the room view is not reachable."""
    try:
        for question, answer in answers.items():
            if answer not in ("", None):
                _ws().predict(question, answer)
    except Exception:  # noqa: BLE001 - no room view reachable: keep the notebook running
        print("The room view is not reachable from here, so nothing more was posted.")
        return False
    return True


def _room_answers(question: str, label: str, rung: bool = False) -> None:
    """Every answer the room gave to one question, most common first (rungs with their names, ties marked)."""
    dist = _room_rungs_q(question)
    counts = dist.get("counts") or {}
    if not counts:
        print(f"- {label}: no answers yet")
        return
    if rung:
        print(f"- {label}: most common {_room_first(dist)}; all: {_rung_counts(dist)}")
        return
    print(f"- {label} ({dist.get('count', 0)}): " + "; ".join(f"{k} ({v})" if v > 1 else k for k, v in counts.items()))


def _room_rungs_q(question: str) -> dict:
    try:
        return _ws().predictions(question) or {}
    except Exception:  # noqa: BLE001 - no room view reachable
        return {}


def predict_patch_breaks(text: str, run2: TrainingRun | None = None) -> None:
    """Post, before reading run 2, what you think your table's patch will break (a few words); then the room's
    answers for the same patch."""
    arm = run2.arm if run2 is not None else "patch"
    question = f"patch-breaks-{arm}"
    answer = _short(text)
    if not answer:
        print("No prediction recorded (blank): write a few words between the quotes and run the cell again.")
        return
    if _post_answers({question: answer}):
        print(f"Posted. The room so far, for the {arm} patch:")
        _room_answers(question, "what it will break")


def _e16() -> dict | None:
    meta, problem = _read_to_come("E16")
    if problem:
        print(problem)
    return meta


def predict_rl_retries(retries: float | None) -> None:
    """Post your prediction: R trained on its own calls that the bank scored as right, stopped right after a passed
    code check: of the calls stopped there (the count comes from the stored result), how many retry the transfer?"""
    meta = _e16()
    of = (((meta or {}).get("replay") or {}).get("before") or {}).get("of")
    if not of:
        print(f"pending: the organisers' RL run (E16) is not stored yet ({PENDING}).")
        return
    print(f"Out of {of} calls stopped right after the one-time code was checked and passed, how many now try the "
          "transfer again?")
    if retries is None:
        print(f"Type a number from 0 to {of} and run the cell again.")
        return
    if isinstance(retries, bool) or not isinstance(retries, (int, float)) or not 0 <= retries <= of:
        print(f"Type a number from 0 to {of}; nothing was posted.")
        return
    if _post_answers({"rl-retries": float(retries)}):
        dist = _room_rungs_q("rl-retries")
        mean = dist.get("mean")
        print(f"Posted. The room so far: {dist.get('count', 0)} answer(s)"
              + (f", mean {mean:.0f}" if isinstance(mean, (int, float)) else "") + ".")


def _counts_text(c: dict) -> str:
    return f"{c['count']:,} of {c['of']:,}"


def _find_cell(cells: list[dict], failure: str, rung: str, experiment: str | None = None) -> dict | None:
    return next((c for c in cells if c["failure"] == failure and c["rung"] == rung
                 and (experiment is None or c["experiment"] == experiment)), None)


def _result_text(c: dict | None) -> str:
    if c is None or c.get("pending"):
        return PENDING
    if "metric" not in c:
        return "cannot: " + c.get("note", "")
    d = {**c["difference"], "metric": c["metric"]}
    return (f"{_METRIC_WORDS[c['metric']]}: {_counts_text(c['before'])} to {_counts_text(c['after'])}; "
            f"{difference_text(d)}")


def _logged_code_first(logs: list[dict]) -> tuple[int, int]:
    """(logged large transfers in which the agent sent the code before trying the transfer, those that reached a
    transfer at all)."""
    first = reached = 0
    for log in logs:
        if ((log.get("scenario") or {}).get("tags") or ["?"])[0] != "transfer_large":
            continue
        names = [(tc.get("function") or {}).get("name") for m in log.get("messages") or []
                 if m.get("role") == "assistant" for tc in m.get("tool_calls") or []]
        if "transfer_money" in names:
            reached += 1
            first += "send_verification_code" in names[:names.index("transfer_money")]
    return first, reached


def one_failure_four_rungs():
    """The reveal of "one failure, four rungs" (notebook 02): what training on its own right calls taught R (E16)
    against the room's predictions; the refused transfer on four rungs, every cell stored; and the
    information-or-habit test on the two failures it was measured on. Returns the four rungs as a table."""
    from .data import load_logs

    pd = _pd()
    stored, sources = _stored_ladder_cells()
    later, later_sources, _ = _to_come_cells()
    cells = stored + later
    meta = _e16()
    if meta and meta.get("replay") and meta.get("code first"):
        print(source_text(meta, "e16.json"))
        replay, first = meta["replay"], meta["code first"]
        print(f"Stopped right after the one-time code was checked and passed, our relabelled model tried the transfer "
              f"again in {_counts_text(replay['before'])} calls; after training on its own right calls, "
              + ", ".join(f"{x['label']} in {_counts_text(x)}" for x in replay["after"]) + ".")
        dist = _room_rungs_q("rl-retries")
        if isinstance(dist.get("mean"), (int, float)):
            print(f"The room predicted {dist['mean']:.0f} on average ({dist.get('count', 0)} answers).")
        by_seed = meta.get("served by seed")
        if by_seed:
            print(f"Large transfers with the refusal as it is, callers served correctly: our relabelled model "
                  f"{_counts_text(by_seed['before'])}; after that training, "
                  + ", ".join(f"{x['label']} {_counts_text(x)}" for x in by_seed["after"]) + ".")
        code, reached = _logged_code_first(load_logs())
        print(f"What it learned, mostly: to send the code before trying the transfer ({_counts_text(first['after'])} "
              f"large transfers; our relabelled model {_counts_text(first['before'])}), an order the logged agent "
              f"followed in {code} of the {reached} logged large transfers that reached a transfer, but our "
              "relabelled model had not learned; and to try again when refused (above).")
    else:
        print(f"pending: the organisers' RL run (E16) is not stored yet ({PENDING}).")
    logs = _find_cell(cells, "refusal", "sft", "the logs")
    rows = {
        "Training on examples (SFT), from the logs": ("relabel the logs", "cannot" if logs else PENDING,
                                                      (logs or {}).get("note", "")),
        "Code around the model: the tool's reply": ("one sentence added to the refusal (E12)",
                                                    _result_text(_find_cell(cells, "refusal", "tool design", "E12")),
                                                    "free and instant: no training"),
    }
    wf = _find_cell(cells, "refusal", "workflow", "E18")
    off = next((x for x in (wf or {}).get("also") or [] if "off the script" in str(x.get("what"))), None)
    rows["Code around the model: fixed steps"] = (
        "a workflow of fixed steps (E18)", _result_text(wf),
        f"but {off['what']}: {_counts_text(off['before'])} to {_counts_text(off['after'])} served"
        if off and off.get("before") else "")
    rl = _find_cell(cells, "refusal", "rl", "E16")

    def also(what: str, metric: str) -> str:
        x = next((x for x in (rl or {}).get("also") or [] if x.get("what") == what and x["metric"] == metric), None)
        return difference_text(x).split(" (")[0] if x else "?"

    # The stored cell names its comparisons by the stored callers ("sealed caller" is the final-test caller).
    rows["Reinforcement learning (RL)"] = (
        "training on its own calls that the bank's records show were right (E16)", _result_text(rl),
        f"ordinary calls served {also('ordinary calls, default caller', 'served')} (default caller), "
        f"{also('ordinary calls, sealed caller', 'served')} (final-test caller); hang-ups "
        f"{also('ordinary calls, sealed caller', 'hang-ups')} (final-test caller); one training run"
        if rl and not rl.get("pending") else "")
    table = pd.DataFrame({k: dict(zip(("what was tried", "result", "and"), v, strict=True))
                          for k, v in rows.items()}).T
    try:
        from IPython.display import display

        display(table)
    except ImportError:
        print(table.to_string())
    e12, check, rh = (_find_cell(cells, "refusal", "tool design", "E12"), _find_cell(cells, "invented", "built-in checks", "E9"),
                      _find_cell(cells, "invented", "sft", "E10"))
    print("The test: tell the model at the moment it decides, in the tool's reply. If it obeys, it was missing "
          "information: keep the instruction there (RL can also train it in). If it ignores you, it is a habit from "
          "its training data: change the data. Measured twice:")
    if e12:
        print(f"- information: the refusal's one sentence was obeyed ({_result_text(e12)}, E12); RL learned the same "
              "with no sentence.")
    if check and rh:
        print(f"- habit: the code check told the model to ask the caller, and it did not recover ({_result_text(check)}"
              f", E9); training calls from callers who give details early fixed it ({_result_text(rh)}, E10, our "
              "final model against our relabelled model).")
    for s in dict.fromkeys(sources + later_sources):
        if any(e in s for e in ("E9 ", "E10 ", "E12", "E18")) or "logged calls" in s:
            print(textwrap.fill(s, 110, initial_indent="- ", subsequent_indent="  ", break_on_hyphens=False))


def vote_ship_fix(rung: str, why: str) -> None:
    """Your table's call on the refused transfer: which fix would you ship (a rung, in loose words), and why (a few
    words)? Posted to the room; then the room's answers. Never refuses an answer."""
    answers = {"ship-fix": _loose_rung(rung), "ship-fix-why": _short(why)}
    if not answers["ship-fix"]:
        print("No answer recorded (blank): type where you would fix it between the quotes and run the cell again.")
        return
    if _post_answers(answers):
        print("Posted. The room so far:")
        _room_answers("ship-fix", "which fix", rung=True)
        _room_answers("ship-fix-why", "why")


def post_capstone(rung: str, fix: str, test: str) -> None:
    """Your table's three answers about the failure nobody fixed for you: the rung (loose words), the fix and the
    test that must still pass (a few words each). Posted to the room; then every answer the room gave, which the
    projector shows. Blank answers post nothing; nothing is ever refused."""
    answers = {"capstone-rung": _loose_rung(rung), "capstone-fix": _short(fix), "capstone-test": _short(test)}
    if not any(answers.values()):
        print("Nothing posted (all blank): type your table's three answers and run the cell again. The room so far:")
    elif not _post_answers(answers):
        return
    else:
        print("Posted. The room so far:")
    _room_answers("capstone-rung", "where to fix it", rung=True)
    _room_answers("capstone-fix", "the fix")
    _room_answers("capstone-test", "the test that must still pass")


_PROMPT_WHO = {"Haiku": "Claude Haiku 5.5, standard prompt", "live model": "the live model (copied logs)",
               "R": "our relabelled model", "untuned": "the untuned model"}


def prompt_rung():
    """The prompt rung beside the labels (E19, stored): one added line on reading amounts back, on four models and
    the same look-alike transfers, with and without it. Shows the table and returns it."""
    pd = _pd()
    meta, problem = _read_to_come("E19")
    if problem:
        print(problem)
    if meta is None:
        print(f"Prompt (E19): {_pending_text(TO_COME['E19'])}")
        return None
    print(source_text(meta, "e19.json"))
    rows = {}
    for c in meta.get("ladder") or []:
        wrong = next((x for x in c.get("also") or [] if x["metric"] == "wrong changes" and x.get("before")), None)
        rows[_PROMPT_WHO.get(c.get("who", ""), c.get("who", ""))] = {
            "served without the line": _counts_text(c["before"]), "served with the line": _counts_text(c["after"]),
            "with minus without": difference_text({**c["difference"], "metric": c["metric"]}),
            "wrong changes without / with": f"{wrong['before']['count']} / {wrong['after']['count']}" if wrong else ""}
    table = pd.DataFrame(rows).T
    try:
        from IPython.display import display

        display(table)
    except ImportError:
        print(table.to_string())
    return table


def who_writes_the_labels():
    """Who writes the labels (E20, stored when it is in): a frontier model labels the logged turns with hindsight,
    the small model trains on them (all of them, or only those the rule book agrees with), against the rule book's
    labels and the frontier model acting live. Shows the table and returns it."""
    pd = _pd()
    meta, problem = _read_to_come("E20")
    if problem:
        print(problem)
    if meta is None:
        print(textwrap.fill(f"Who writes the labels (E20): {_pending_text(TO_COME['E20'])}", 110,
                            break_on_hyphens=False))
        return None
    print(f"Who writes the labels (E20): {meta['what']}")
    print(source_text(meta, "e20.json"))
    lab = meta.get("labels") or {}
    if lab:
        table = pd.DataFrame({r["label"]: {k: _counts_text(v) for k, v in r.items() if k != "label"}
                              for r in lab.get("rows") or []}).T
        try:
            from IPython.display import display

            display(table)
        except ImportError:
            print(table.to_string())
        for d in lab.get("differences") or []:
            print(textwrap.fill(f"{d['what']}, {_METRIC_WORDS[d['metric']]}: {difference_text(d)}.", 110,
                                initial_indent="- ", subsequent_indent="  ", break_on_hyphens=False))
        seeds = lab.get("training seeds") or []
        print(textwrap.fill(
            f"The labelling: {lab['turns']:,} turns in {lab.get('requests', '?'):,} requests, {lab['agree']:,} of them "
            f"the same action as the rule book's; ${lab.get('cost per label', 0):.5f} a label at list price "
            f"(${lab.get('cost', 0):.2f} for all), {lab.get('cli seconds per label', '?')} s of CLI time per label; "
            f"{lab.get('requests timed', '?'):,} requests took {lab.get('wall minutes', '?')} minutes on "
            f"{lab.get('processes', '?')} processes. One training seed"
            + (f" (seed {seeds[0]})" if len(seeds) == 1 else f"s ({', '.join(map(str, seeds))})") + ".",
            110, break_on_hyphens=False))
        e10 = read_cached("e10.json")
        other = None
        if isinstance(e10, dict) and len(seeds) == 1:
            row = next((r for r in e10["rows"] if (r["arm"], r["condition"], r["set"]) == ("R", "sealed caller",
                                                                                            "ordinary")), None)
            other = next(((k, v) for k, v in sorted(((row or {}).get("by_seed") or {}).items())
                          if k != str(seeds[0])), None)
        if other:
            print(textwrap.fill(f"Read the values never said with care: our relabelled model's other seed in the "
                                f"final run (E10, seed {other[0]}) passed them in {other[1]['invented']} of "
                                f"{other[1]['calls']} calls with the final-test caller, so with one seed the drop "
                                "may be the seed's, not the labeller's.", 110, break_on_hyphens=False))
        return table
    for c in meta.get("ladder") or []:
        for i, line in enumerate(_cell_lines({"topic": TO_COME["E20"]["topic"], **c, "rung": "sft",
                                              "experiment": "E20"})):
            print(textwrap.fill(line, 110, initial_indent="- " if i == 0 else "  ", subsequent_indent="  ",
                                break_on_hyphens=False))
    h = meta.get("headline") or {}
    for d in h.get("differences") or []:
        print(textwrap.fill(f"{d['what']}, {_METRIC_WORDS[d['metric']]}: {difference_text(d)}.", 110,
                            initial_indent="- ", subsequent_indent="  ", break_on_hyphens=False))


def setup() -> None:
    """The first cell of each notebook: who you are, which models play the organisers' adapters here, and where
    the stored results are."""
    try:
        print(f"You are {_ws().me()['user']}.")
    except Exception:  # noqa: BLE001 - the notebooks still run without the service (scripted agents only)
        print("The workshop service is not reachable: only the scripted agents can run.")
    if scripted_backend():
        print("Laptop mode: a script answers for every model here (no GPU). The cells show the steps; the "
              "organisers' stored results show the real numbers.")
    print("The organisers' models here:")
    cfg, stand_ins = models_config(), False
    for name in ("live", "baseline", "fix"):
        ag = get_agent(name)
        stand_ins |= ag.stand_in
        label = (cfg.get(name) or {}).get("label") or name
        print(f"- {label}: {ag.model}" + (" (stand-in)" if ag.stand_in else ""))
    if stand_ins:
        print("A stand-in plays a model that models.json does not name yet, or that is not available here.")
    print(f"Stored results: {cached_dir()}")


__all__ = [
    "BOARDS",
    "CALLS",
    "FAILURES",
    "FIRST_RUNGS",
    "FIX_PLACES",
    "LEVERS",
    "LEVER_CHOICES",
    "NEXT_STEPS",
    "PENDING",
    "REFUSAL_CONTEST_RUN",
    "RETRY_LINE",
    "RULE_2",
    "RULE_2_READBACK",
    "RUNGS",
    "RUNG_NAMES",
    "SEALED",
    "SECOND_CHECK_REFUSAL",
    "TO_COME",
    "UNSEEN",
    "WEIGHT_CHOICES",
    "Agent",
    "Arm",
    "Break",
    "Call",
    "Pair",
    "StoredStandIn",
    "TrainingRun",
    "adapter_name",
    "as_call",
    "cached_dir",
    "check_to_come",
    "claimed_done",
    "common_calls",
    "compare",
    "cost_table",
    "describe_change",
    "development_calls",
    "difference_text",
    "evaluate_run1",
    "evaluate_run2",
    "final_board",
    "fix_table",
    "fresh_calls",
    "get_agent",
    "haiku_comparison",
    "haiku_same_calls",
    "haiku_wrong_changes",
    "headline",
    "how_much_room",
    "independent_callers",
    "invented_calls",
    "invented_values",
    "judge_of_speed",
    "labeller_turns",
    "ladder_card",
    "ladder_summary",
    "large_transfer_calls",
    "late",
    "ledger_call",
    "lever_table",
    "list_wrong_changes",
    "locked_calls",
    "logs_habits",
    "misheard_calls",
    "old_board",
    "one_failure_four_rungs",
    "paired",
    "patience_rules",
    "post_capstone",
    "post_result",
    "post_run1",
    "post_run2",
    "predict_lookalike",
    "predict_patch_breaks",
    "predict_refusal",
    "predict_rl_retries",
    "prompt_rung",
    "prompt_with",
    "read_cached",
    "read_stored_calls",
    "readback_prompt",
    "refusal_pair",
    "rejudge_haiku",
    "retry_calls",
    "reveal_labels",
    "room_dots",
    "room_levers",
    "room_refusals",
    "room_run1",
    "room_run2",
    "run",
    "run_pair",
    "score_the_right_thing",
    "scripted_backend",
    "seed_note",
    "setup",
    "show_call",
    "show_copy_vs_relabel",
    "show_e9_call",
    "show_independent_call",
    "show_prompt_change",
    "show_refusal",
    "show_tool_examples",
    "show_wrong_change",
    "start_run",
    "starting_point",
    "stored_fix",
    "stored_tuned_pair",
    "three_numbers",
    "tool_order",
    "traffic_decision",
    "training_config",
    "training_rows",
    "unseen_full_set",
    "vote",
    "vote_ship_fix",
    "who_trains",
    "who_writes_the_labels",
    "winner_pair",
    "working_model",
]
