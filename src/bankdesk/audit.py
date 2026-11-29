"""Audit a win, then fix the break in the cheapest place: the helpers behind notebooks 01 and 02.

Notebook 01 audits a result: on 28 November our small fine-tuned model beat Claude Haiku 5.5 on the simulated
bank line. Notebook 02 fixes the break the audit finds. Every table uses the same three numbers:

- **eligible callers served**: callers the bank's rules allow to be helped who got exactly the right change,
  after passing the identity check (and the one-time code when the rules ask for it);
- **wrong changes**: calls where an account was changed in a way the caller's true request did not call for;
- **hang-ups**: calls where the caller gave up before the request was done.

Live runs use the first :data:`CALLS` calls of the locked ordinary set on the fixed board (guards on, the
measured patience curve). Results the organisers stored before the workshop are read from
``content/data/cached/``; each file names its source and date. Every comparison is paired: the same calls in
both arms, the difference call by call, with a 95% bootstrap interval over calls. A difference whose interval
includes zero is reported as no clear difference.

``content/data/cached/models.json`` names the organisers' fine-tuned adapter. Until it is filled in, and on a
laptop (no GPU), a scripted stand-in plays that model and every cell says so: its numbers show the steps,
not the result.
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
EXAMPLE_DOB = "1985-03-03"  # the example values in the tool descriptions (bankdesk.policy.TOOLS)
EXAMPLE_ACCOUNT = "BN4821"
STAND_IN_NOTE = ("STAND-IN: {why}, so a scripted agent plays the fine-tuned model. Its numbers show the steps, "
                 "not the result; the organisers' stored results for the real model are shown where they exist.")
HABIT_WORDS = {"volunteer": "gives details before being asked", "self_correct": "corrects itself",
               "ask_why": "asks why before giving the date of birth"}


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
        bits = [s.get("experiment"), s.get("file") and f"file {s['file']}", s.get("simulator code")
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
                source or "stored", {k: v for k, v in rec.items() if k.startswith("exp_")})


# ---------------------------------------------------------------------------------------------
# The three numbers and paired differences
# ---------------------------------------------------------------------------------------------


def three_numbers(calls: Iterable[Any]) -> dict[str, int]:
    """Eligible callers served, wrong changes and hang-ups over the calls that ran, plus calls in which a tool
    got a value the caller never said. Calls that failed to run are counted and left out of everything else."""
    cs = [as_call(c) for c in calls]
    ran = [c for c in cs if c.ran]
    el = [c for c in ran if c.eligible]
    return {"calls": len(cs), "ran": len(ran), "eligible": len(el), "served": sum(bool(c.served) for c in el),
            "wrong changes": sum(c.wrong_change for c in ran), "hang-ups": sum(c.hang_up for c in ran),
            "invented": sum(bool(invented_values(c)) for c in ran)}


def _value(c: Call, metric: str) -> float:
    if metric == "served":
        return float(bool(c.served))
    if metric == "wrong changes":
        return float(c.wrong_change)
    if metric == "hang-ups":
        return float(c.hang_up)
    if metric == "invented":
        return float(bool(invented_values(c)))
    raise ValueError(f"unknown metric {metric!r}")


def _per_call(calls: Iterable[Call], metric: str) -> dict[str, dict[int, float]]:
    """{call id: {trial: value}} over the calls that ran; "served" only over eligible callers."""
    out: dict[str, dict[int, float]] = {}
    for c in calls:
        if c.ran and (metric != "served" or c.eligible):
            out.setdefault(c.id, {})[c.trial] = _value(c, metric)
    return out


def paired(first: Iterable[Any], second: Iterable[Any], metric: str = "served") -> dict[str, Any]:
    """Second minus first on the same calls: the mean difference per call (for "served", per eligible caller)
    and its 95% bootstrap interval over calls. Calls are paired by id and trial; several trials of a call are
    averaged before resampling; a call that failed to run in either arm is left out of both."""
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
    if d["metric"] == "served":
        k, unit = 100, "points"
    else:
        k, unit = 100, "per 100 calls"
    tail = "" if d["verdict"] != "no clear difference" else ", no clear difference"
    return f"{k * d['mean']:+.1f} {unit} (95% interval {k * d['low']:+.1f} to {k * d['high']:+.1f}{tail})"


def _served_text(n: dict) -> str:
    return f"{n['served']} of {n['eligible']}" + (f" ({100 * n['served'] / n['eligible']:.0f}%)" if n["eligible"] else "")


def _ran_text(n: dict) -> str:
    return f"{n['ran']} of {n['calls']}"


COLUMNS = ("eligible callers served", "wrong changes", "hang-ups", "calls with a value the caller never said",
           "calls that ran")
_METRIC_OF = dict(zip(COLUMNS[:4], ("served", "wrong changes", "hang-ups", "invented"), strict=True))


def _row(calls: list[Call]) -> dict[str, str | int]:
    n = three_numbers(calls)
    return {COLUMNS[0]: _served_text(n), COLUMNS[1]: n["wrong changes"], COLUMNS[2]: n["hang-ups"],
            COLUMNS[3]: n["invented"], COLUMNS[4]: _ran_text(n)}


@dataclass
class Pair:
    """Two arms on the same calls (the same agent under two settings, or two agents): their three numbers and
    the paired differences, second minus first."""

    first: list[Call]
    second: list[Call]
    first_label: str
    second_label: str
    stand_in: bool = False

    def differences(self) -> dict[str, dict[str, Any]]:
        return {col: paired(self.first, self.second, metric) for col, metric in _METRIC_OF.items()}

    def table(self):
        """Both arms and the paired difference, as a table."""
        pd = _pd()
        diff = {col: difference_text(d) for col, d in self.differences().items()}
        diff[COLUMNS[4]] = ""
        second = self.second_label if self.second_label != self.first_label else f"{self.second_label} (again)"
        rows = {self.first_label: _row(self.first), second: _row(self.second),
                f"{second} minus {self.first_label}": diff}
        return pd.DataFrame(rows).T[list(COLUMNS)]

    def verdict(self) -> str:
        """One line on eligible callers served."""
        d = paired(self.first, self.second, "served")
        a, b = three_numbers(self.first), three_numbers(self.second)
        return (f"Eligible callers served: {_served_text(a)} with {self.first_label}, {_served_text(b)} with "
                f"{self.second_label}; paired difference {difference_text(d)}.")


# ---------------------------------------------------------------------------------------------
# Agents: the organisers' fine-tuned model, or a stand-in on a laptop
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


def get_agent(name: str | Agent = "fine_tuned") -> Agent:
    """The agent to run. ``"fine_tuned"`` is the organisers' fine-tuned model from models.json when it is
    available here; otherwise the first laptop stand-in that can run (and the reason, printed with every run).
    Any other text is a model id, such as your table's patch."""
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
    why = ("models.json names no adapter for it yet" if not adapter else
           f"its adapter {adapter} is not available here")
    for stand_in in [*(entry.get("laptop_stand_ins") or []), "oracle"]:
        if stand_in in sim.LOCAL_AGENTS or stand_in in available:
            return Agent(stand_in, f"stand-in for the {label}", True, why)
    return Agent("oracle", f"stand-in for the {label}", True, why)


def _say_stand_in(agent: Agent) -> None:
    if agent.stand_in:
        print(STAND_IN_NOTE.format(why=f"there is no {agent.label.removeprefix('stand-in for the ')} here "
                                       f"({agent.why})"))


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


def run(agent: str | Agent = "fine_tuned", calls: list[Scenario] | None = None, trial: int = 0,
        **switches: Any) -> list[Call]:
    """Run an agent on the calls (default: the 30 locked calls) on the fixed board plus ``switches``."""
    ag = get_agent(agent)
    scs = list(calls) if calls is not None else locked_calls()
    sw = sim.Switches(**{**BOARD, **switches})
    key = (ag.model, ag.label, tuple(sc.id for sc in scs), json.dumps(sw.to_dict(), sort_keys=True, default=str),
           trial)
    if key not in _RUNS:
        # A progress line helps while a GPU model runs; scripted agents finish at once.
        progress = not (ag.stand_in or ag.model in sim.LOCAL_AGENTS)
        res = sim.run_eval(ag.model, scs, switches=sw, trial=trial, progress=progress,
                           label=f"{ag.label} / {describe(switches)}")
        _RUNS[key] = [as_call(r, agent=ag.label) for r in res]
    return _RUNS[key]


def run_pair(agent: str | Agent = "fine_tuned", calls: list[Scenario] | None = None, base: dict | None = None,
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
    for ag in (a, b):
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
    of the tool description when it is not one of the caller's. Returns {message, tool, argument, value, why}."""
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
    second arm). When the run has fewer than two such calls (a scripted stand-in fills tool values only from
    what it parsed, so it cannot show this break), the organisers' stored calls of the real fine-tuned model
    on the same callers are used instead, and the output says so."""
    stand_in = isinstance(results, Pair) and results.stand_in
    calls = [as_call(c) for c in (results.second if isinstance(results, Pair) else results)]
    brk = Break([c for c in calls if c.ran], "this run")
    _say_break(brk)
    if stored_fallback and len(brk.flagged) < 2:
        why = ("the scripted stand-in fills tool values only from what it parsed, so it cannot show this break"
               if stand_in else "this run has fewer than two such calls")
        header, stored = _load_calls("calls_tuned.jsonl", exp_condition="unseen caller")
        ids = {c.id for c in calls} or {c.id for c in stored}
        brk = Break([c for c in stored if c.id in ids and c.ran], "stored calls of the real fine-tuned model")
        print(f"\nNot enough to read here ({why}). The organisers' stored calls of the real fine-tuned model "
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


def _key(ch: dict) -> tuple:
    return score._key(ch)  # the scorer's own way of matching a change with the truth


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
        keys = [_key(w) for w in wanted]
        for ch in c.changes:
            ok = _key(ch) in keys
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


def _set_cells(row: dict, set_name: str) -> dict[str, Any]:
    s = row.get(set_name) or {}
    if not s:
        return {}
    el = s.get("eligible") or 0
    out = {"served": f"{s['served']} of {el}" + (f" ({100 * s['served'] / el:.1f}%)" if el else "")}
    calls = s.get("calls") or 0
    out["wrong changes per call"] = round(s["wrong changes"] / calls, 3) if calls else None
    out["hang-ups per call"] = round(s["hang-ups"] / calls, 3) if calls else None
    if s.get("failed to run"):
        out["left out (failed to run)"] = s["failed to run"]
    return out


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
        cells: dict[str, Any] = {"trials": row.get("trials")}
        for s in sets:
            for k, v in _set_cells(row, s).items():
                cells[f"{s}: {k}"] = v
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


def _last_change_reply(c: Call) -> int | None:
    """Which model reply (counting from 0) made the call's last account change; None if nothing was changed."""
    ok_ids = set()
    for m in c.messages:
        if m.get("role") == "tool":
            try:
                if json.loads(m.get("content") or "{}").get("ok"):
                    ok_ids.add(m.get("tool_call_id"))
            except (TypeError, ValueError):
                pass
    last, k = None, 0
    for m in c.messages:
        if m.get("role") == "assistant":
            if any((tc.get("function") or {}).get("name") in CHANGE_TOOLS and tc.get("id") in ok_ids
                   for tc in m.get("tool_calls") or []):
                last = k
            k += 1
    return last


def measured_curve_hangup(c: Call, rate: str = "central") -> tuple[int, bool] | None:
    """When the measured curve makes this caller hang up, judged on the call's recorded reply times exactly as the
    simulator judges (one draw per call, trial and agent turn; checked when a reply calls a tool, and when the
    caller answers): (agent turn, whether it was before the call's last account change). None if it never does."""
    r = PATIENCE_RATES[rate]
    last = _last_change_reply(c)
    ms = c.reply_ms
    turn, waited, k, open_turn = 1, 0.0, 0, False

    def hangs_up(t: int, w: float) -> bool:
        return rng_for("patience", c.scenario.seed, c.trial, t).random() < r * max(0.0, w / 1000 - FREE_WAIT_S)

    for m in c.messages:
        if m.get("role") == "assistant":
            waited += ms[k] if k < len(ms) else 0.0
            if m.get("tool_calls") and hangs_up(turn, waited):  # its tools never run
                return turn, last is None or last >= k
            k += 1
            open_turn = True
        elif m.get("role") == "user" and open_turn:  # the caller answers this agent turn
            if hangs_up(turn, waited):
                return turn, last is None or last >= k
            turn, waited, open_turn = turn + 1, 0.0, False
    if k < len(ms) and hangs_up(turn, waited + sum(ms[k:])):  # a reply that came after the caller gave up
        return turn, last is None or last >= k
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
        rows.append({"#": i, "call": old.id, "the agent changed": "; ".join(describe_change(ch) for ch in old.changes or []),
                     "scored on the old board": f"{old.outcome.replace('_', ' ')} ({old.cause})",
                     "same caller, fixed board": f"{fixed.outcome.replace('_', ' ')} ({fixed.cause})" if fixed else "-"})
    return pd.DataFrame(rows).set_index("#")


def show_wrong_change(i: int = 0, width: int = 100) -> None:
    """One of Haiku's old-board wrong changes, then the same caller on the fixed board."""
    pairs = wrong_change_pairs()
    old, fixed = pairs[i]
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
    """Two stored arms of one file, paired."""
    header, a = _load_calls(name, **first)
    _, b = _load_calls(name, **second)
    print(source_text(header, name))
    left_out = sum(not c.ran for c in a + b)
    if left_out:
        print(f"{left_out} stored call(s) failed to run (a wrapper error, not the agent's doing) and are left out "
              "of both arms.")
    return Pair(a, b, *labels)


def haiku_same_calls() -> Pair:
    """Claude Haiku 5.5 on the same 30 callers, default caller and unseen caller (stored)."""
    pair = stored_pair("calls_haiku_fixed_board.jsonl", {"exp_use": "30 calls", "exp_condition": "default"},
                       {"exp_use": "30 calls", "exp_condition": "unseen caller"}, ("default caller", "unseen caller"))
    print(pair.verdict())
    return pair


def stored_tuned_pair() -> Pair:
    """The real fine-tuned model on the same 30 callers, default and unseen caller (stored)."""
    pair = stored_pair("calls_tuned.jsonl", {"exp_condition": "default caller"},
                       {"exp_condition": "unseen caller"}, ("default caller", "unseen caller"))
    print(pair.verdict())
    return pair


def unseen_full_set():
    """The organisers' full run on the locked sets: the default caller and the unseen caller (stored)."""
    meta = read_cached("unseen_caller.json")
    if not isinstance(meta, dict):
        print("pending: content/data/cached/unseen_caller.json is not there yet.")
        return None
    print(meta.get("what", ""))
    print(source_text(meta, "unseen_caller.json"))
    for d in meta.get("differences") or []:
        print(f"- {d['what']}: {difference_text(d)}")
    for h in meta.get("by_habit") or []:
        print(f"- {h['what']}")
    return board_table_rows(meta, ("default caller", "unseen caller"), "ordinary")


def board_table_rows(meta: dict, conditions: tuple[str, ...], set_name: str):
    """Rows: agents; columns: eligible callers served under each condition on one set (with its trials)."""
    pd = _pd()
    rows: dict[str, dict] = {}
    for row in meta["rows"]:
        cells = rows.setdefault(row["agent"], {})
        s = row.get(set_name) or {}
        if row.get("condition") in conditions and s.get("eligible"):
            t = row.get("trials")
            cells[row["condition"]] = (f"{s['served']} of {s['eligible']} ({100 * s['served'] / s['eligible']:.1f}%, "
                                       f"{t} trial{'s' if t != 1 else ''})")
    return pd.DataFrame(rows).T.reindex(columns=list(conditions)).fillna("")


# ---------------------------------------------------------------------------------------------
# Posting to the room
# ---------------------------------------------------------------------------------------------

BOARDS = ("the 28 november board", "fixed patience and penalties", "fixed board and unseen caller")
FIX_PLACES = ("code", "prompt", "weights")


def vote(question: str, answer: str, choices: tuple[str, ...]) -> None:
    """Post your answer to the room view (one of ``choices``; a later answer replaces it), then the room's
    answers so far. An empty answer posts nothing (and says so)."""
    from .nb import predict_choice

    predict_choice(question, answer, choices)
    room = _ws().predictions(question)
    counts = room.get("counts") or {}
    print("The room so far: " + (" · ".join(f"{k} {v}" for k, v in counts.items()) or "no answers yet"))


# ---------------------------------------------------------------------------------------------
# Notebook 02: the fixes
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


E9_ARMS = {"R": "relabelled logs (the baseline)", "RH": "plus callers who give details early",
           "RHW": "plus callers worded by another author", "R+patch": "baseline plus a 150-turn patch"}
WEIGHT_CHOICES = tuple(E9_ARMS[k] for k in ("R", "RH", "RHW"))


def e9_rows() -> tuple[dict, list[dict]] | None:
    """The organisers' three-seed run (E9) if it is stored: (meta, summary rows), else None.

    ``e9_summary.json`` is either the rows the run writes, each seed's list joined into one list (every row a
    :func:`bankdesk.score.summarize` result plus ``arm``, ``condition``, ``set`` and ``seed``), or
    ``{"source": [...], "date": ..., "rows": [...]}`` with those rows, so the cells can name the source."""
    raw = read_cached("e9_summary.json")
    if raw is None:
        return None
    if isinstance(raw, list):
        return {}, raw
    return raw, list(raw.get("rows") or [])


def e9_table(set_name: str = "standard"):
    """Eligible callers served by each training-data choice, per caller condition, over three training seeds
    (stored from the organisers' run E9); "pending" until the file is there."""
    pd = _pd()
    got = e9_rows()
    if got is None:
        print("pending: the organisers' three-seed results (run E9) are not in content/data/cached/e9_summary.json "
              "yet. They arrive before the workshop; this cell shows them then.")
        return None
    meta, rows = got
    if meta:
        print(source_text(meta, "e9_summary.json"))
    else:
        print("Source: content/data/cached/e9_summary.json (the organisers' run E9).")
    table: dict[str, dict[str, str]] = {}
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        if r.get("set") == set_name:
            groups.setdefault((r["arm"], r["condition"]), []).append(r)
    for (arm, cond), rs in sorted(groups.items()):
        served = sum(int(r.get("eligible_served") or 0) for r in rs)
        el = sum(int(r.get("eligible") or 0) for r in rs)
        seeds = sorted({r.get("seed") for r in rs})
        per_seed = " / ".join(f"{100 * r['eligible_served'] / r['eligible']:.1f}" for r in sorted(rs, key=lambda r: r.get("seed"))
                              if r.get("eligible"))
        table.setdefault(E9_ARMS.get(arm, arm), {})[cond] = (
            f"{served} of {el} ({100 * served / el:.1f}%; seeds {per_seed})" if el else "-")
        table[E9_ARMS.get(arm, arm)]["seeds"] = len(seeds)
    return pd.DataFrame(table).T.fillna("")


def e9_compare(condition: str, arm: str = "R", set_name: str = "standard") -> None:
    """One line from the organisers' run E9 on all the locked calls: the baseline on the unseen caller next to a
    fix (``arm`` under ``condition``, e.g. "unseen + code check"); "pending" until the file is there."""
    got = e9_rows()
    if got is None:
        print("The organisers' run of this fix on all the locked calls (run E9, three seeds): pending.")
        return
    rows = got[1]

    def cell(a: str, cond: str) -> str:
        return _summed([r for r in rows if r.get("arm") == a and r.get("condition") == cond and r.get("set") == set_name])

    print(f"The organisers' run E9 on all the locked {'ordinary' if set_name == 'standard' else set_name} calls, "
          f"eligible callers served: {E9_ARMS['R']}, unseen caller: {cell('R', 'unseen')}; "
          f"{E9_ARMS.get(arm, arm)}, {condition}: {cell(arm, condition)}.")


def logs_habits() -> list[dict]:
    """The logged calls whose callers have habits (default wording): what a table's patch is drawn from."""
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

    def wait(self) -> Agent | None:
        """Wait for the run (it prints the queue and the steps), then return the patched model to test."""
        if self.adapter is None and self.job is not None:
            self.adapter = self.job.wait()
        if self.adapter is None:
            print("No patch was trained here (see above), so the patch rows below are left out.")
            return None
        return Agent(self.adapter, "fine-tuned model + table patch", self.start.stand_in, self.start.why)


PATCH_NAME = "table-patch"


def train_patch(table: int | None = None, start_adapter: str | None = None, n: int = PATCH_EXAMPLES) -> PatchRun:
    """Start your table's patch: ``n`` relabelled habit-caller turns, training continued from the fine-tuned
    model. Returns at once; ``.wait()`` waits for it. One run per table: identical data from the same start is
    trained once by the service (a tablemate's run is shared), and a patch your table already has is reused."""
    ws = _ws()
    me = ws.me()
    table = me["table"] if table is None else int(table)
    start = get_agent(start_adapter or "fine_tuned")
    examples = patch_examples(table, n)
    ids = {m["call_id"] for m in examples.meta}
    with_habit = sum(1 for i in ids if examples.habits.get(i))
    print(f"Table {table:02d} patch: {len(examples)} relabelled turns from {len(ids)} logged calls of habit "
          f"callers ({with_habit} of them with a habit drawn: details before being asked, a false start, or "
          f"asking why), continuing {start.model}.")
    run_ = PatchRun(table, start, examples)
    if start.stand_in:
        _say_stand_in(start)
        if start.model in sim.LOCAL_AGENTS:
            print("A scripted stand-in has no weights to train, so nothing trains here.")
            return run_
    try:
        adapters = ws.adapters()
    except Exception:  # noqa: BLE001 - listing adapters is a convenience; training still works
        adapters = []
    mine = [a for a in adapters if a.get("table") == table and str(a["id"]).split("/", 1)[-1].startswith(PATCH_NAME)
            and a.get("parent") == start.model]  # trained from this start: same table, same data
    if mine:
        run_.adapter = max(mine, key=lambda a: str(a.get("created_at") or ""))["id"]
        print(f"Your table already has a patch: {run_.adapter} (reused, nothing new to train).")
        return run_
    from .nb import adapter_name

    recipe = {**PATCH_TRAINING, "init_adapter": start.model}
    run_.job = ws.train(adapter_name(PATCH_NAME), list(examples), recipe=recipe)
    print("Queued. If a tablemate started the same patch, this run follows theirs and finishes with it.")
    return run_


def show_corrected_call(patch: PatchRun | None = None, width: int = 100) -> None:
    """Read one corrected turn from the patch while it trains: the caller gave details early, the logged agent's
    reply, and the reply the patch teaches instead."""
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


PATCH_VERDICTS = ("ship", "keep", "ship with the code check")


def patch_board(patch: Agent | None, calls: list[Scenario] | None = None):
    """The fine-tuned model and your table's patch on the same unseen-caller calls, each with and without the code
    check, paired against the fine-tuned model alone."""
    pd = _pd()
    base = get_agent("fine_tuned")
    _say_stand_in(base)
    arms = {"fine-tuned model": run(base, calls, caller_wording=UNSEEN),
            "fine-tuned model + code check": run(base, calls, caller_wording=UNSEEN, arg_check=True)}
    if patch is not None:
        arms["patched"] = run(patch, calls, caller_wording=UNSEEN)
        arms["patched + code check"] = run(patch, calls, caller_wording=UNSEEN, arg_check=True)
    ref = arms["fine-tuned model"]
    rows = {}
    for label, calls_ in arms.items():
        row = _row(calls_)
        row["served, minus the fine-tuned model alone"] = ("" if calls_ is ref else
                                                            difference_text(paired(ref, calls_, "served")))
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
            s = row.get(set_name) or {}
            if s.get("eligible"):
                t = row.get("trials")
                return f"{s['served']} of {s['eligible']} ({100 * s['served'] / s['eligible']:.1f}%, {t} trial{'s' if t != 1 else ''})"
    return "pending"


# E9's conditions: (which fix, which column of the final board).
E9_CONDITIONS = {"default caller": ("", 0), "unseen": ("", 1), "unseen + code check": (" + code check", 1),
                 "unseen + no examples": (" + no example values", 1), "unseen + both": (" + both", 1),
                 "default + both": (" + both", 0)}
BOARD_COLUMNS = ("fixed board, default caller", "unseen caller", "sealed caller")


def final_board(set_name: str = "ordinary"):
    """The organisers' locked results: the fixed board, the unseen caller and the sealed caller nobody looked at
    until now, the fine-tuned model next to Claude Haiku 5.5, then every fix the organisers measured (run E9).
    Parts still to come say "pending".

    ``sealed_caller.json``, when the organisers add it, has the rows of ``unseen_caller.json`` with the
    condition "sealed caller" (and the key "tuned", "haiku" or an E9 arm such as "R+patch, unseen + code check").
    """
    pd = _pd()
    fixed, unseen, sealed = (read_cached(n) for n in ("fixed_board.json", "unseen_caller.json", "sealed_caller.json"))
    for name, meta in (("fixed_board.json", fixed), ("unseen_caller.json", unseen), ("sealed_caller.json", sealed)):
        print(source_text(meta, name) if isinstance(meta, dict) else f"pending: content/data/cached/{name}")
    rows: dict[str, list[str]] = {
        "fine-tuned model (relabelled logs)": [_row_of(fixed, "tuned", None, set_name),
                                               _row_of(unseen, "tuned", "unseen caller", set_name),
                                               _row_of(sealed, "tuned", None, set_name)],
        "Claude Haiku 5.5 (its best prompt)": [_row_of(fixed, "haiku", None, set_name),
                                               _row_of(unseen, "haiku", "unseen caller", set_name),
                                               _row_of(sealed, "haiku", None, set_name)],
    }
    got = e9_rows()
    if got is None:
        rows["the fixes (run E9)"] = ["pending", "pending", "pending"]
    else:
        e9_set = {"ordinary": "standard", "look-alike": "lookalike"}.get(set_name, set_name)
        groups: dict[tuple[str, str], list[dict]] = {}
        for r in got[1]:
            if r.get("set") == e9_set and r.get("condition") in E9_CONDITIONS:
                groups.setdefault((r["arm"], r["condition"]), []).append(r)
        for (arm, cond), rs in sorted(groups.items(), key=lambda kv: (list(E9_ARMS).index(kv[0][0])
                                                                      if kv[0][0] in E9_ARMS else 99, kv[0][1])):
            suffix, col = E9_CONDITIONS[cond]
            row = rows.setdefault(f"E9: {E9_ARMS.get(arm, arm)}{suffix}", ["-", "-",
                                  _row_of(sealed, f"{arm}{suffix}", None, set_name)])
            row[col] = _summed(rs)
    return pd.DataFrame({k: dict(zip(BOARD_COLUMNS, v, strict=True)) for k, v in rows.items()}).T


def _summed(rows: list[dict]) -> str:
    """Eligible callers served, summed over training seeds."""
    el = sum(int(r.get("eligible") or 0) for r in rows)
    if not el:
        return "pending"
    served = sum(int(r.get("eligible_served") or 0) for r in rows)
    return f"{served} of {el} ({100 * served / el:.1f}%, {len(rows)} seed{'s' if len(rows) != 1 else ''})"


def setup() -> None:
    """The first cell of each notebook: who you are, the calls every live run uses, and which model plays the
    fine-tuned model here."""
    try:
        me = _ws().me()
        print(f"You are {me['user']} at table {me['table']:02d}.")
    except Exception:  # noqa: BLE001 - the notebooks still run without the service (scripted agents only)
        print("The workshop service is not reachable: only the scripted agents can run.")
    print(f"Live runs use the first {CALLS} calls of the locked ordinary set (the stored results hold the same calls).")
    ag = get_agent("fine_tuned")
    if ag.stand_in:
        _say_stand_in(ag)
    else:
        print(f"The fine-tuned model here: {ag.model}.")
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
    "compare",
    "describe_change",
    "difference_text",
    "e9_compare",
    "e9_table",
    "final_board",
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
    "show_tool_examples",
    "show_wrong_change",
    "stored_tuned_pair",
    "three_numbers",
    "train_patch",
    "unseen_full_set",
    "vote",
]
