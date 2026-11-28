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
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable, Sequence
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
    """Score one call from its final account changes. Returns ``{outcome, dollars, cause}``."""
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
    return {"outcome": outcome, "dollars": prices.of(outcome), "cause": cause}


# ---------------------------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------------------------


def _scored(results: Iterable[CallResult]) -> list[CallResult]:
    return [r for r in results if not r.error]


def bootstrap_ci(values: Sequence[float], level: float = 0.9, n_boot: int = 2000, seed: int = 0) -> tuple:
    """Percentile bootstrap interval of the mean (resampling calls)."""
    vals = list(values)
    if not vals:
        return (float("nan"), float("nan"))
    r = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[r.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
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
        "errors": len(all_results) - n,
    }


def compare(
    named: dict[str, Iterable[CallResult]], prices: Prices = PRICES, sort_by: str = "dollars_per_call"
):
    """One row per agent: dollars per call (with 90% interval), accuracy, hang-ups, response time.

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
                "accuracy": r(s["accuracy"]),
                "resolution rate": r(s["resolution_rate"]),
                "wrong changes": r(s["wrong_change_rate"]),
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


def paired_difference(a: Iterable[CallResult], b: Iterable[CallResult], prices: Prices = PRICES) -> dict:
    """Dollars per call of ``a`` minus ``b`` on the same scenarios, with a paired 90% bootstrap interval.

    Only calls that both sides completed are paired. With fewer than :data:`MIN_PAIRED_CALLS` pairs the
    verdict is "insufficient data".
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
    lo, hi = bootstrap_ci(diffs)
    mean = sum(diffs) / len(diffs)
    verdict = "no clear difference" if lo <= 0 <= hi else ("better" if mean > 0 else "worse")
    return {"difference": mean, "ci_low": lo, "ci_high": hi, "calls": len(common), "verdict": verdict}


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
        )

    def to_dict(self) -> dict:
        """Plain dict for JSON."""
        return {k: v for k, v in self.__dict__.items() if v is not None}
