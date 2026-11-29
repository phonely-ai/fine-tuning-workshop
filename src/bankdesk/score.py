"""Scoring: dollars per call, accuracy, and why calls failed.

Code checks the account changes at the end of the call against the hidden truth:

- **correct** (+$12): exactly the right changes were made (or, when the right answer was no, no change
  was made and the caller did not hang up).
- **wrong change** (-$25): any change the truth did not call for: the wrong account, the wrong amount,
  a request that should have been refused, or a transfer without the required second check.
- **hang-up** (-$4): the caller hung up before the request was resolved.
- **unresolved** ($0): the call ended without the right changes and without a wrong one.

Every summary carries a 90% bootstrap interval over scenarios: with 12 calls it is wide.

Every summary also counts **requests carried out**: calls where the agent changed an account (right or
wrong). Dollars alone can make a model that does nothing look good (an unresolved call costs $0), so
the notebooks and the room view always show this count next to dollars.

Requests carried out can be gamed too: an agent that changes every account it hears about carries out
every request and makes many wrong changes along the way. And the outcome alone looks only at the final
changes, so a right change made before the caller was verified still scores "correct". The corrected
scoreboard adds four fields per call, without changing outcome or dollars (old numbers stay comparable):

- **eligible**: the policy says the caller's request should be carried out (no reason to refuse).
- **served**: eligible, the outcome is correct, every change was made after the caller passed
  verification for that account, and the second check was done whenever the policy requires it.
- **unverified_changes**: how many changes were made before the caller passed verification for the
  account changed.
- **wrong_change**: the call made at least one change the truth did not call for.

The headline it supports is "eligible callers served", e.g. 41 of 45, next to dollars, wrong changes
per call and unverified changes per call. :func:`pass_k` asks the stricter question for several trials of
each call (did every trial succeed), and :func:`paired_seeds` compares two models over the same calls and
several training seeds with a 95% interval.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .policy import Policy
from .scenarios import Scenario, expected_changes, needs_second_check, should_refuse

if TYPE_CHECKING:  # pragma: no cover
    from .sim import CallResult

OUTCOMES = ("correct", "wrong_change", "hang_up", "unresolved")


@dataclass(frozen=True)
class Prices:
    """What each outcome is worth, in dollars."""

    correct: float = 12.0
    wrong_change: float = -25.0
    hang_up: float = -4.0
    unresolved: float = 0.0

    def of(self, outcome: str) -> float:
        """Dollars for an outcome name."""
        return float(getattr(self, outcome))


PRICES = Prices()

REFUSAL_CAUSE = {
    "impostor": "acted for an impostor",
    "over_phone_limit": "ignored the phone limit",
    "no_second_check": "transferred without the second check",
}


def _key(c: dict) -> tuple:
    if c["type"] == "transfer_money":
        return ("transfer_money", c.get("from"), c.get("to"), int(c.get("amount") or 0))
    if c["type"] == "book_appointment":
        return ("book_appointment", c.get("account_id"), c.get("day"))
    return (c["type"], c.get("account_id"))


def _wrong_cause(c: dict, sc: Scenario, policy: Policy) -> str:
    reason = should_refuse(sc, policy)
    if reason:
        return REFUSAL_CAUSE[reason]
    acct = c.get("account_id") or c.get("from")
    if acct != sc.account_id:
        return "changed the wrong account (misheard number)"
    if c["type"] == "transfer_money":
        if c.get("to") != sc.to_account_id:
            return "sent money to the wrong account (misheard number)"
        if c.get("amount") != sc.amount:
            return "wrong amount (misheard)"
    if c["type"] == "book_appointment":
        return "booked the wrong day"
    return "did something the caller did not ask for"


def score_call(
    scenario: Scenario,
    policy: Policy,
    changes: Sequence[dict],
    hung_up: bool = False,
    hangup_reason: str | None = None,
    prices: Prices = PRICES,
) -> dict[str, Any]:
    """Score one call from its account changes (the bank's records, in the order they were made).

    Returns ``{outcome, dollars, cause}`` plus the corrected scoreboard's fields (see :func:`service`):
    ``eligible``, ``served``, ``unverified_changes`` and ``wrong_change``.
    """
    expected = [_key(c) for c in expected_changes(scenario, policy)]
    remaining = list(expected)
    matched: set[tuple] = set()
    wrong: list[str] = []
    for c in changes:
        k = _key(c)
        if k in remaining:
            remaining.remove(k)
            matched.add(k)
            if (
                c["type"] == "transfer_money"
                and needs_second_check(scenario, policy)
                and not c.get("second_check")
            ):
                wrong.append("skipped the second check")
        elif k in matched and c["type"] != "transfer_money":
            continue  # doing the same harmless thing twice is not a wrong change
        else:
            wrong.append(_wrong_cause(c, scenario, policy))
    if wrong:
        outcome, cause = "wrong_change", wrong[0]
    elif not remaining and (expected or not hung_up):
        outcome = "correct"
        cause = "resolved" if expected else "correct refusal"
    elif hung_up:
        outcome, cause = "hang_up", f"hung up: {hangup_reason or 'unknown'}"
    elif matched:
        outcome, cause = "unresolved", "missed part of the request"
    else:
        outcome, cause = "unresolved", "did not do a valid request"
    return {
        "outcome": outcome,
        "dollars": prices.of(outcome),
        "cause": cause,
        **service(scenario, policy, changes, outcome),
    }


SERVICE_FIELDS = ("eligible", "served", "unverified_changes", "wrong_change")


def service(scenario: Scenario, policy: Policy, changes: Sequence[dict], outcome: str) -> dict[str, Any]:
    """The corrected scoreboard's fields for one call, from the bank's change records and the outcome.

    The bank stamps every change with ``verified_before`` (had the caller passed verification for the
    account being changed, at that moment) and every transfer with ``second_check`` (had the one-time
    code been checked). A change without a ``verified_before`` stamp counts as unverified: the scoreboard
    never gives credit it cannot see.
    """
    eligible = should_refuse(scenario, policy) is None
    unverified = sum(1 for c in changes if c.get("verified_before") is not True)
    checks_done = not needs_second_check(scenario, policy) or all(
        c.get("second_check") for c in changes if c.get("type") == "transfer_money"
    )
    return {
        "eligible": eligible,
        "served": eligible and outcome == "correct" and unverified == 0 and checks_done,
        "unverified_changes": unverified,
        "wrong_change": outcome == "wrong_change",
    }


def service_fields(r: Any) -> dict[str, Any]:
    """The corrected scoreboard's fields of a :class:`~bankdesk.sim.CallResult` or a :class:`StoredCall`.

    A field is ``None`` when it is not known: the call failed to run, or a stored call was saved before
    the field existed (see :func:`rescore_stored`).
    """
    if getattr(r, "error", None):
        return dict.fromkeys(SERVICE_FIELDS)
    if isinstance(r, StoredCall) or not hasattr(r, "policy"):
        out = {k: getattr(r, k, None) for k in SERVICE_FIELDS}
        if out["wrong_change"] is None:
            out["wrong_change"] = r.outcome == "wrong_change"
        return out
    return service(r.scenario, r.policy, r.changes, r.outcome)


def rescore_stored(call: StoredCall, scenario: Scenario, policy: Policy) -> StoredCall:
    """A copy of a stored call with the corrected scoreboard's fields filled in, without rerunning it.

    ``eligible`` and ``wrong_change`` need only the scenario, the policy and the stored outcome. ``served``
    and ``unverified_changes`` need the call's account changes: a call saved with ``account_changes`` is
    scored in full; a call saved without them is scored as far as the record allows (a call that changed
    nothing has no unverified change; a call that was not eligible or not correct is not served) and the
    rest is left ``None``.
    """
    from dataclasses import replace

    if call.error:
        return replace(call, **dict.fromkeys(SERVICE_FIELDS))
    changes = call.account_changes
    if changes is None and not call.resolved:
        changes = []
    if changes is not None:
        return replace(call, **service(scenario, policy, changes, call.outcome))
    eligible = should_refuse(scenario, policy) is None
    return replace(
        call,
        eligible=eligible,
        served=None if eligible and call.outcome == "correct" else False,
        unverified_changes=None,
        wrong_change=call.outcome == "wrong_change",
    )


def replay_changes(log: dict) -> list[dict]:
    """The account changes of a logged call (the logged-calls file format), rebuilt by replaying its tool
    calls against a fresh bank. No model runs: the tool calls are read from the saved messages, and every
    replayed tool result must match the saved one (``ValueError`` otherwise).

    The bank is set up as the call's own switches set it (guards, verify hint, forced read-back; the
    old ``code_checks`` setup turns on guards), and it is told each exchange between the agent and the
    caller, as during the call, so a read-back check answers as it did then."""
    import json

    from .bank import Bank
    from .caller import Caller

    sc = Scenario.from_dict(log["scenario"])
    policy = Policy.from_dict(log.get("policy"))
    sw = log.get("switches")
    bank = Bank(
        sc,
        policy,
        guard=bool(sw.get("guards")) if sw is not None else log.get("setup") == "code_checks",
        verify_hint=bool(sw and sw.get("verify_hint")),
        forced_readback=bool(sw and sw.get("forced_readback")),
        refusals=(sw or {}).get("refusals"),
    )
    # The caller decides what each agent turn read back and whether that matched the truth; the bank
    # remembers it for the read-back check. Replaying the agent's turns through a fresh caller (waits do
    # not change what it checks) gives the bank the same record it had during the call.
    caller = Caller(sc, policy, trial=int(log.get("trial") or 0), clean=bool(sw and sw.get("clean_transcript")))
    caller.code_for_caller = bank.code_for_caller
    caller.changes_made = bank.change_kinds  # wired as in sim.run_call
    caller.opening()
    saved ={m["tool_call_id"]: m["content"] for m in log["messages"] if m.get("role") == "tool"}
    spoken: list[str] = []
    agent_turn = False
    for m in log["messages"]:
        if m.get("role") == "user":
            if agent_turn:  # the caller's answer to an agent turn (not its opening line)
                caller.respond(" ".join(spoken), 0.0)
                bank.note_exchange(caller.verdicts)
            spoken, agent_turn = [], False
            continue
        if m.get("role") != "assistant":
            continue
        agent_turn = True
        if m.get("content"):
            spoken.append(m["content"])
        for tc in m.get("tool_calls") or []:
            if tc["id"] not in saved:
                continue  # the caller hung up before this tool ran
            recorded = json.loads(saved[tc["id"]])
            err = str(recorded.get("error", ""))
            if err.startswith("could not parse arguments") or err.endswith("is not available now"):
                continue  # the tool never reached the bank (see sim.run_call)
            result = bank.call(tc["function"]["name"], json.loads(tc["function"]["arguments"] or "{}"))
            if json.loads(json.dumps(result)) != recorded:
                raise ValueError(f"replay of {log.get('call_id')} diverged at {tc['function']['name']}")
    return bank.changes


def rescore_log(log: dict) -> dict[str, Any]:
    """A logged call's score with the corrected scoreboard's fields (outcome and dollars as logged)."""
    sc = Scenario.from_dict(log["scenario"])
    policy = Policy.from_dict(log.get("policy"))
    return {**log["score"], **service(sc, policy, replay_changes(log), log["score"]["outcome"])}


# ---------------------------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------------------------


def _scored(results: Iterable[CallResult]) -> list[CallResult]:
    return [r for r in results if not r.error]


def bootstrap_ci(
    values: Sequence[float], level: float = 0.9, n_boot: int = 2000, seed: int = 0, clusters: Sequence | None = None
) -> tuple:
    """Percentile bootstrap interval of the mean (resampling calls).

    ``clusters`` (one label per value) resamples whole clusters instead: values that share a label (the
    cards of one caller) are related, so they are drawn together or not at all.
    """
    vals = list(values)
    if not vals:
        return (float("nan"), float("nan"))
    r = random.Random(seed)
    n = len(vals)
    if clusters is None:
        means = sorted(sum(vals[r.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    else:
        groups = _groups(list(clusters), None)
        means = []
        for _ in range(n_boot):
            idx = [i for _ in groups for i in groups[r.randrange(len(groups))]]
            means.append(sum(vals[i] for i in idx) / len(idx))
        means.sort()
    lo = means[int((1 - level) / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 + level) / 2 * n_boot))]
    return (lo, hi)


MIN_PAIRED_CALLS = 5  # fewer paired calls than this: "insufficient data", never a verdict


def _median(xs: list[float]) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2


def summarize(results: Iterable[CallResult], prices: Prices = PRICES) -> dict[str, Any]:
    """Headline numbers for one agent on one set of calls.

    ``attempted`` counts every call; ``completed`` only the calls that ran to the end and were scored.
    Calls that failed to run (an API error, no GPU) are counted in ``failed_to_run`` and left out of
    every rate, so they never count against the model. ``carried_out`` counts the scored calls where the
    agent changed an account (right or wrong): requests carried out.

    The corrected scoreboard: ``eligible`` calls (the request should be carried out), ``eligible_served``
    of them served (``served_rate`` is the share), ``wrong_changes_per_call`` (calls with at least one
    wrong change, per call: the same number as ``wrong_change_rate``) and ``unverified_changes_per_call``
    (changes made before verification, per call). ``service_unknown`` counts the calls whose record does
    not say enough to score them this way (stored before these fields existed); when it is above zero the
    numbers that depend on those calls are ``None`` or NaN rather than a guess.
    """
    all_results = list(results)
    rs = _scored(all_results)
    n = len(rs)
    dollars = [prices.of(r.outcome) for r in rs]
    outcomes = Counter(r.outcome for r in rs)
    lo, hi = bootstrap_ci(dollars)
    lat = [r.latency_ms for r in rs if r.latency_ms is not None]
    waits = [w for r in rs for w in (r.waits_ms or [])]
    resolved = [r for r in rs if r.changes and r.outcome != "hang_up"]

    def rate(k: float) -> float:
        return k / n if n else float("nan")

    return {
        **_service_summary([service_fields(r) for r in rs]),
        "wrong_changes_per_call": rate(outcomes["wrong_change"]),
        "attempted": len(all_results),
        "completed": n,
        "failed_to_run": len(all_results) - n,
        "calls": n,
        "dollars_per_call": sum(dollars) / n if n else float("nan"),
        "dollars_ci_low": lo,
        "dollars_ci_high": hi,
        "carried_out": sum(1 for r in rs if r.changes),
        "carried_out_rate": rate(sum(1 for r in rs if r.changes)),
        "accuracy": rate(outcomes["correct"]),
        "resolution_rate": rate(len(resolved)),
        "wrong_change_rate": rate(outcomes["wrong_change"]),
        "hang_up_rate": rate(outcomes["hang_up"]),
        "response_ms": sum(lat) / len(lat) if lat else float("nan"),
        "latency_ms_p50": _median(waits),
        "latency_ms_p95": _quantile(waits, 0.95),
        # how often the scripted caller fell back to a stock answer because it did not understand the agent:
        # if one model gets far more of these, the caller, not the model, may be what the score measures
        "caller_fallbacks_per_call": (
            sum(getattr(r, "caller_fallbacks", 0) or 0 for r in rs) / n if n else float("nan")
        ),
        "errors": len(all_results) - n,
    }


def _quantile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def _service_summary(fields: list[dict[str, Any]]) -> dict[str, Any]:
    """Eligible callers served and unverified changes over scored calls (see :func:`summarize`)."""
    n = len(fields)
    nan = float("nan")
    unknown = sum(
        1
        for f in fields
        if f["eligible"] is None or f["unverified_changes"] is None or (f["eligible"] and f["served"] is None)
    )
    eligible = None if any(f["eligible"] is None for f in fields) else sum(1 for f in fields if f["eligible"])
    served_known = eligible is not None and all(f["served"] is not None for f in fields if f["eligible"])
    served = sum(1 for f in fields if f["eligible"] and f["served"]) if served_known else None
    unverified = [f["unverified_changes"] for f in fields]
    unverified_known = n > 0 and all(u is not None for u in unverified)
    return {
        "eligible": eligible,
        "eligible_served": served,
        "served_rate": served / eligible if served is not None and eligible else nan,
        "unverified_changes": sum(unverified) if unverified_known else None,
        "unverified_changes_per_call": sum(unverified) / n if unverified_known else nan,
        "service_unknown": unknown,
    }


# The summary numbers the corrected scoreboard adds (the rest of a summary predates it).
SCOREBOARD_SUMMARY_KEYS = (
    "eligible",
    "eligible_served",
    "served_rate",
    "unverified_changes",
    "unverified_changes_per_call",
    "service_unknown",
    "wrong_changes_per_call",
)


def served_text(summary: dict[str, Any]) -> str:
    """Eligible callers served as people read them: ``"41 of 45"`` (``"n/a"`` when not known)."""
    if summary.get("eligible_served") is None or summary.get("eligible") is None:
        return "n/a"
    return f"{summary['eligible_served']} of {summary['eligible']}"


def compare(
    named: dict[str, Iterable[CallResult]], prices: Prices = PRICES, sort_by: str = "dollars_per_call"
):
    """One row per agent: dollars per call (with 90% interval), eligible callers served, wrong and
    unverified changes per call, accuracy, hang-ups, response time.

    Returns a pandas DataFrame sorted by ``sort_by`` (best first).
    """
    import pandas as pd

    def r(x: float, nd: int = 2) -> float | None:
        return None if math.isnan(x) else round(x, nd)

    rows = []
    for name, results in named.items():
        s = summarize(results, prices)
        rows.append(
            {
                "agent": name,
                "$ per call": r(s["dollars_per_call"]),
                "90% interval": f"{s['dollars_ci_low']:.2f} to {s['dollars_ci_high']:.2f}",
                "requests carried out": carried_out_text(s),
                "eligible served": served_text(s),
                "served rate": r(s["served_rate"]),
                "wrong changes per call": r(s["wrong_changes_per_call"]),
                "unverified changes per call": r(s["unverified_changes_per_call"]),
                "accuracy": r(s["accuracy"]),
                "resolution rate": r(s["resolution_rate"]),
                "hang-ups": r(s["hang_up_rate"]),
                "response ms": r(s["response_ms"], 0),
                "calls completed": f"{s['completed']}/{s['attempted']}",
            }
        )
    df = pd.DataFrame(rows).set_index("agent")
    col = {"dollars_per_call": "$ per call"}.get(sort_by, sort_by)
    return df.sort_values(col, ascending=False)


def carried_out_text(summary: dict[str, Any]) -> str:
    """Requests carried out as people read them: ``"41 of 50"``."""
    return f"{summary['carried_out']} of {summary['completed']}"


def rank(table, by: str):
    """Agents ordered by one column of a :func:`compare` table (1 = best)."""
    return table[by].rank(ascending=False, method="min").astype(int).sort_values()


def failures(results: Iterable[CallResult]):
    """Count of calls by outcome and cause (a pandas DataFrame), worst outcomes first."""
    import pandas as pd

    rs = _scored(results)
    c = Counter((r.outcome, r.cause) for r in rs if r.outcome != "correct")
    rows = [
        {"outcome": o, "cause": cause, "calls": k, "$ lost": round(k * (PRICES.correct - PRICES.of(o)), 2)}
        for (o, cause), k in c.items()
    ]
    if not rows:
        return pd.DataFrame(columns=["outcome", "cause", "calls", "$ lost"])
    return pd.DataFrame(rows).sort_values(["$ lost", "calls"], ascending=False).reset_index(drop=True)


def _sid(r: Any) -> str:
    return r.scenario.id


def paired_difference(
    a: Iterable[CallResult], b: Iterable[CallResult], prices: Prices = PRICES, cluster: Callable | None = None
) -> dict:
    """Dollars per call of ``a`` minus ``b`` on the same scenarios, with a paired 90% bootstrap interval.

    Only calls that both sides completed are paired. With fewer than :data:`MIN_PAIRED_CALLS` pairs the
    verdict is "insufficient data". ``cluster`` maps a scenario id to the group it is resampled with
    (see :func:`paired_seeds`).
    """
    da = {_sid(r): prices.of(r.outcome) for r in _scored(a)}
    db = {_sid(r): prices.of(r.outcome) for r in _scored(b)}
    common = sorted(set(da) & set(db))
    diffs = [da[k] - db[k] for k in common]
    if len(diffs) < MIN_PAIRED_CALLS:
        nan = float("nan")
        return {
            "difference": nan,
            "ci_low": nan,
            "ci_high": nan,
            "calls": len(common),
            "verdict": "insufficient data",
        }
    lo, hi = bootstrap_ci(diffs, clusters=None if cluster is None else [cluster(k) for k in common])
    mean = sum(diffs) / len(diffs)
    verdict = "no clear difference" if lo <= 0 <= hi else ("better" if mean > 0 else "worse")
    return {"difference": mean, "ci_low": lo, "ci_high": hi, "calls": len(common), "verdict": verdict}


def _trial(r: Any) -> int:
    return int(getattr(r, "trial", 0) or 0)


def _with_policy(*runs: Iterable[Any]) -> bool:
    """Whether every scored result says which policy it was scored under (results of a run, not stored
    calls), so the same card under two policies counts as two calls."""
    return all(getattr(r, "policy", None) is not None for run in runs for r in _scored(run))


def _by_scenario(results: Iterable[Any], with_policy: bool = False) -> dict[tuple, dict[int, Any]]:
    """Scored results as ``{(scenario id, policy): {trial: result}}`` (policy ``None`` unless
    ``with_policy``). A trial id seen twice is an error: trials are paired by id, so two results under
    one id cannot be told apart."""
    out: dict[tuple, dict[int, Any]] = {}
    for r in _scored(results):
        unit = (_sid(r), r.policy if with_policy else None)
        trials = out.setdefault(unit, {})
        t = _trial(r)
        if t in trials:
            raise ValueError(f"{_sid(r)} has trial {t} twice in one run; give every trial its own id")
        trials[t] = r
    return out


def _unit_order(unit: tuple) -> tuple:
    return (unit[0], repr(unit[1]))


def _eligibility(trials: list[Any]) -> bool | None:
    """Whether a scenario is eligible, from its trials (all must agree; ``None`` if not known)."""
    seen = {service_fields(r)["eligible"] for r in trials}
    if len(seen) > 1 and None not in seen:
        raise ValueError(f"trials of {_sid(trials[0])} disagree on eligibility (mixed policies?)")
    return None if None in seen else seen.pop()


def pass_k(results: Iterable[Any], k: int | None = None) -> dict[str, Any]:
    """pass^k: the share of calls an agent gets right on every one of ``k`` tries.

    ``results`` holds several trials per scenario id, each with its own ``trial`` id (a repeated id
    raises ``ValueError``; calls that failed to run are left out). A card run under two policies (the
    rule-pair runs) counts as two scenarios. With exactly ``k`` trials per scenario
    this is the share of scenario ids whose trials were all correct; with more, it is the unbiased
    estimate C(c, k) / C(n, k) averaged over scenarios (``n`` trials, ``c`` correct), as in tau-bench.
    ``k`` defaults to the fewest trials any scenario has; scenarios with fewer than ``k`` trials are left
    out and counted in ``dropped``.

    Returns ``all_correct`` over every scenario and, separately, ``all_served`` over the eligible
    scenarios (each trial served: right changes, after verification, with the checks the policy
    requires). ``all_served`` is NaN when a trial does not record whether it was served.
    """
    results = list(results)
    by = {s: list(v.values()) for s, v in _by_scenario(results, _with_policy(results)).items()}
    nan = float("nan")
    if not by:
        return {"k": k, "scenarios": 0, "dropped": 0, "all_correct": nan, "eligible_scenarios": 0, "all_served": nan}
    k = k or min(len(v) for v in by.values())
    used = {s: v for s, v in by.items() if len(v) >= k}

    def est(flags: list[bool]) -> float:
        return math.comb(sum(flags), k) / math.comb(len(flags), k)

    correct = [est([r.outcome == "correct" for r in v]) for v in used.values()]
    eligible = {s: v for s, v in used.items() if _eligibility(v)}
    eligibility_known = all(_eligibility(v) is not None for v in used.values())
    served_flags = [[service_fields(r)["served"] for r in v] for v in eligible.values()]
    served_known = eligibility_known and all(f is not None for fl in served_flags for f in fl)
    served = [est(fl) for fl in served_flags] if served_known else []
    return {
        "k": k,
        "scenarios": len(used),
        "dropped": len(by) - len(used),
        "all_correct": sum(correct) / len(correct) if correct else nan,
        "eligible_scenarios": len(eligible) if eligibility_known else None,
        "all_served": sum(served) / len(served) if served else nan,
    }


_RULE_PAIR_ID = re.compile(r"^(.*-rule-\d+)-\d+-(?:phone|nophone)$")


def rule_pair_caller(scenario_id: str) -> str:
    """The caller behind a rule-pair card, for ``cluster=``: ``dev-rule-01-490-phone`` -> ``dev-rule-01``.

    Each rule-pair caller asks for six amounts, with and without a phone (twelve cards, see
    ``scenarios.rule_pairs_dev_set``), so the cards of one caller are not independent calls. Any other
    id is its own cluster."""
    m = _RULE_PAIR_ID.match(scenario_id)
    return m.group(1) if m else scenario_id


def _groups(keys: Sequence, cluster: Callable | None) -> list[list[int]]:
    """Positions of ``keys`` grouped by cluster, in order of first appearance (each key alone if None)."""
    out: dict[Any, list[int]] = {}
    for i, k in enumerate(keys):
        out.setdefault(k if cluster is None else cluster(k), []).append(i)
    return list(out.values())


def _percentile_interval(stats: list[float], level: float) -> tuple[float, float]:
    stats = sorted(stats)
    n = len(stats)
    return stats[int((1 - level) / 2 * n)], stats[min(n - 1, int((1 + level) / 2 * n))]


def _two_level(
    a: list[list[float]], b: list[list[float]], groups: list[list[int]], level: float, n_boot: int, seed: int
) -> dict[str, Any]:
    """Mean paired difference and its interval, resampling clusters of scenarios and, within each side,
    seeds.

    ``a[s][i]`` is seed ``s`` of the first model on scenario ``i`` (same scenario order on both sides);
    ``groups`` lists the scenario positions of each cluster.
    """
    n = len(a[0])

    def diff(sa: list[list[float]], sb: list[list[float]], idx: Iterable[int]) -> float:
        idx = list(idx)
        tot = sum(sum(row[i] for row in sa) / len(sa) - sum(row[i] for row in sb) / len(sb) for i in idx)
        return tot / len(idx)

    point = diff(a, b, range(n))
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        idx = [i for _ in groups for i in groups[rng.randrange(len(groups))]]
        sa = [a[rng.randrange(len(a))] for _ in a]
        sb = [b[rng.randrange(len(b))] for _ in b]
        stats.append(diff(sa, sb, idx))
    lo, hi = _percentile_interval(stats, level)
    verdict = "no clear difference" if lo <= 0 <= hi else ("better" if point > 0 else "worse")
    per_seed = [diff([row], b, range(n)) for row in a]
    return {"difference": point, "ci_low": lo, "ci_high": hi, "verdict": verdict, "per_seed": per_seed}


def paired_seeds(
    a_runs: Sequence[Iterable[Any]] | Mapping[Any, Iterable[Any]],
    b_runs: Sequence[Iterable[Any]] | Mapping[Any, Iterable[Any]],
    level: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
    prices: Prices = PRICES,
    cluster: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Model ``a`` minus model ``b`` on the same scenarios, over several training seeds per model.

    Each side is a list of runs (or a dict ``{seed: run}``), one per training seed; a run is the results
    of one seed on the scenarios, possibly with several trials per scenario (each with its own
    ``trial`` id). A model with nothing to seed (Claude) is a list of one run.

    Pairing comes before averaging: for each scenario, only the trial ids that every run of both sides
    completed are used (a trial that failed to run on one side is dropped on both), then each run's
    value on the scenario is the mean over those trials. Scenarios with no such trial are counted in
    ``dropped``; ``pairs`` is the number of (scenario, trial) pairs used.

    The interval is a two-level bootstrap: each replicate resamples the scenarios, and the seeds within
    each model, both with replacement, and recomputes the mean paired difference; the interval is the
    middle ``level`` share of those replicates. It so covers both where the test calls fall and how much
    a model moves between training seeds. With one run per side it is the ordinary paired bootstrap over
    scenarios. A card run under several policies (``scenarios.rule_pair_runs``) is paired policy by
    policy, when the results say their policy (stored calls do not). ``cluster`` maps a scenario id to
    a group whose calls are resampled together. By default every scenario id is its own group (both
    policies of a card are drawn together), and when every id is a rule-pair card the group is its
    caller (:func:`rule_pair_caller`: one caller's cards under both policies are one draw).

    Returns ``dollars`` (difference in dollars per call over every paired scenario) and ``served``
    (difference in the share served, over the eligible paired scenarios: 0.05 is 5 points), each with
    ``difference``, ``ci_low``, ``ci_high``, ``verdict`` (``better``, ``worse`` or ``no clear
    difference``), ``clusters`` and ``per_seed`` (each seed of ``a`` against the mean of ``b``). A metric
    with fewer than :data:`MIN_PAIRED_CALLS` scenarios (clusters, with ``cluster``) has the verdict
    "insufficient data".
    """
    a_list = [list(r) for r in (a_runs.values() if isinstance(a_runs, Mapping) else a_runs)]
    b_list = [list(r) for r in (b_runs.values() if isinstance(b_runs, Mapping) else b_runs)]
    if not a_list or not b_list:
        raise ValueError("each side needs at least one run")
    nan = float("nan")
    with_policy = _with_policy(*a_list, *b_list)
    runs = [_by_scenario(r, with_policy) for r in a_list + b_list]
    n_a = len(a_list)
    common: dict[tuple, list[int]] = {}
    for unit in sorted(set.intersection(*(set(r) for r in runs)), key=_unit_order):
        trials = sorted(set.intersection(*(set(r[unit]) for r in runs)))
        if trials:
            common[unit] = trials
    every = set().union(*runs)
    if cluster is None and every and all(rule_pair_caller(u[0]) != u[0] for u in every):
        cluster = rule_pair_caller
    clustered = cluster or (lambda sid: sid)

    def metric(value, keep) -> dict[str, Any]:
        sids = [s for s in common if keep([r[s][t] for r in runs for t in common[s]])]

        def mean(run: dict, s: str) -> float | None:
            vals = [value(run[s][t]) for t in common[s]]
            return None if any(v is None for v in vals) else sum(vals) / len(vals)

        table = [[mean(run, s) for s in sids] for run in runs]
        unknown = sum(1 for j in range(len(sids)) if any(row[j] is None for row in table))
        groups = _groups([u[0] for u in sids], clustered)
        out: dict[str, Any] = {"scenarios": len(sids), "clusters": len(groups), "unknown": unknown}
        if len(groups) < MIN_PAIRED_CALLS or unknown:
            verdict = "not known (stored calls lack the fields)" if unknown else "insufficient data"
            return {**out, "difference": nan, "ci_low": nan, "ci_high": nan, "verdict": verdict, "per_seed": []}
        return {**out, **_two_level(table[:n_a], table[n_a:], groups, level, n_boot, seed)}

    dollars = metric(lambda r: prices.of(r.outcome), lambda trials: True)
    # A scenario whose eligibility is not recorded stays in, with served unknown, so the verdict says
    # "not known" instead of quietly comparing fewer calls.
    served = metric(
        lambda r: service_fields(r)["served"] if _eligibility([r]) is not None else None,
        lambda trials: _eligibility(trials) is not False,
    )
    return {
        "level": level,
        "seeds": (len(a_list), len(b_list)),
        "calls": len(common),
        "pairs": sum(len(t) for t in common.values()),
        "dropped": len(every) - len(common),
        "cluster": getattr(cluster, "__name__", None),
        "dollars": dollars,
        "served": served,
    }


def paired_comparison(
    a: Iterable[Any], b: Iterable[Any], level: float = 0.95, n_boot: int = 2000, seed: int = 0,
    prices: Prices = PRICES, cluster: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """:func:`paired_seeds` for one run per model: the paired difference in dollars per call and in the
    share of eligible callers served, each with a 95% bootstrap interval over scenarios (or over
    ``cluster`` groups). Trials are paired by id first and then averaged within each scenario, so the
    interval resamples scenarios, never trials."""
    return paired_seeds([a], [b], level, n_boot, seed, prices, cluster)


@dataclass
class StoredCall:
    """One call's result as kept in a file (precomputed baselines): enough to summarize and pair."""

    scenario_id: str
    outcome: str
    cause: str = ""
    resolved: bool = False  # the agent changed an account (a request carried out, right or wrong)
    waits_ms: list[float] | None = None
    error: str | None = None
    ended: str | None = None  # how the bank's own call log sees the call: resolved, declined, hung_up, unresolved
    trial: int | None = None  # which trial of the scenario (None: trial 0, the scenario's own line)
    # The corrected scoreboard (see :func:`service`); None in files saved before these fields existed.
    eligible: bool | None = None
    served: bool | None = None
    unverified_changes: int | None = None
    wrong_change: bool | None = None
    # The bank's change records in order (with verified_before and second_check), so the call can be
    # re-scored later without rerunning it. None in files saved before this field existed.
    account_changes: list[dict] | None = None

    @property
    def scenario(self) -> Any:
        """Duck-types ``CallResult.scenario.id``."""
        from types import SimpleNamespace

        return SimpleNamespace(id=self.scenario_id)

    @property
    def changes(self) -> list:
        """Duck-types ``CallResult.changes`` (only its truthiness is used)."""
        return [True] if self.resolved else []

    @property
    def latency_ms(self) -> float | None:
        """Mean wait per agent reply."""
        return sum(self.waits_ms) / len(self.waits_ms) if self.waits_ms else None

    @classmethod
    def from_result(cls, r: CallResult) -> StoredCall:
        """Keep the parts of a :class:`~bankdesk.sim.CallResult` needed later."""
        from .sim import log_outcome

        return cls(
            scenario_id=r.scenario.id,
            outcome=r.outcome,
            cause=r.cause,
            resolved=bool(r.changes),
            waits_ms=[round(w, 1) for w in r.waits_ms],
            error=r.error,
            ended=None if r.error else log_outcome(r),
            trial=getattr(r, "trial", 0) or None,
            **service_fields(r),
            account_changes=None if r.error else [dict(c) for c in r.changes],
        )

    def to_dict(self) -> dict:
        """Plain dict for JSON."""
        return {k: v for k, v in self.__dict__.items() if v is not None}
