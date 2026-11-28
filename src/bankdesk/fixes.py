"""Fix one failure: the bank's live model, what it gets wrong, and small training sets that fix one
kind of failure (notebook 02).

The **live model** (:data:`LIVE`, ``shared/live``) is what the bank runs today: the base model trained
by copying every logged call as it was (the ``all-logged-fixed`` design at the base model's standard
size, seed 0). The organisers train it before the event and score it on every test set below, so a
notebook compares a fix with it call by call without running it again.

A **failure type** (:data:`CATALOG`) has a plain name, the score causes it covers, the kinds of call
that exercise it (its *test calls*: :data:`SLICE_CALLS` fresh calls, no account shared with the
logged calls or the test sets), and which logged calls and logged mistakes belong to it. Which types
matter depends on the live model: a person's default type (:func:`assigned_failure`) is one the live
model gets wrong on at least a third of its test calls (:data:`QUALIFY_SHARE`, from the baselines);
anyone can pick any type, with a note when the live model already handles it.

**Building blocks** for a fix's training data, each one line in a notebook, each returning a plain
list of examples (:class:`bankdesk.recipes.Examples`, with notes per example), composable with
:func:`mix`:

- :func:`relabeled`: logged calls of the failure, rewritten with hindsight (corrections of this
  failure first, then the other turns of those calls, then other corrections);
- :func:`generated`: fresh calls of the failure handled end to end by the correct-policy script;
- :func:`ordinary`: ordinary logged calls as logged, so the model does not forget the rest;
- :func:`from_logs`: your own choice of logged calls.

**Finding failures** before fixing one: :func:`mystery_calls` plays some of the live model's failed
test calls again and shows them without saying what went wrong; :func:`reveal` then puts each guess
next to the scoring's cause.

**Round 1, the obvious fix** (:func:`obvious_fix`, :func:`obvious_fix_data`): the logged calls of a
failure, corrected with hindsight. The examples are the same for everyone, so the organisers train it
for every failure type before the event (``shared/obvious-<failure>``) and score it, and a notebook shows
its results at once. **Round 2** is each person's own data, trained live.

:func:`check` runs a trained fix on its failure's test calls and on ordinary calls (or takes its stored
results, when the organisers already ran it), and compares it call by call with the live model on the
calls both completed. "Fixed" is judged by the failure's own
causes, counted before and after on those calls ("acted for an impostor: 22 of 30 before, 0 of 30
after"), with a paired interval: fixed (fewer, clearly), inconclusive (fewer, but the interval
includes zero), not fixed (no fewer) or worse (more, clearly). The dollar change is reported
separately with its own interval. Calls that failed to run are left out of every count.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import textwrap
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from . import mock_policy, recipes, score, sim
from .policy import STANDARD
from .recipes import Examples
from .scenarios import Scenario, eval_account_ids, eval_set, make_scenario, training_scenarios

LIVE = "shared/live"
OBVIOUS_PREFIX = "obvious-"  # round 1: shared/obvious-<failure>, trained by the organisers from LIVE
OBVIOUS_SEED = 0  # the obvious fix's examples are the same for everyone
FIX_EXAMPLES = 100  # examples in one fix (50 to 150 allowed)
MIN_EXAMPLES, MAX_EXAMPLES = 50, 150
# Training settings of a fix: short, continued from the live model (about 25 steps). Rank and alpha
# come from the starting adapter.
FIX_TRAINING: dict = {"batch_size": 4, "epochs": 1, "learning_rate": 2e-4}
SLICE_CALLS = 30  # test calls per failure type
GENERATED_CALLS = 40  # fresh calls per failure type the correct-policy script handles for training
SOURCES = ("relabeled", "generated", "ordinary", "custom")
QUALIFY_SHARE = 1 / 3  # a default failure type: the live model gets at least this share of its test calls wrong
ORDINARY_KINDS = ("card", "password_plus_appointment", "appointment", "transfer_small", "card_plus_password",
                  "password", "transfer_mid")  # fmt: skip


@dataclass(frozen=True)
class Failure:
    """One kind of failure: what it is, how it is scored, and where its calls come from."""

    id: str
    name: str  # plain words, as in "30 of 30 <name> calls"
    description: str
    causes: tuple[str, ...]  # score causes it covers (bankdesk.score)
    test_kinds: tuple[str, ...]  # scenario kinds of its test calls (and of its generated calls)
    log_tags: tuple[str, ...]  # logged calls whose scenario has one of these tags belong to it ...
    mistakes: tuple[str, ...]  # ... (or, with no tags, a logged mistake of these kinds); what relabeling corrects
    seed: int  # test calls use seed + i; generated calls seed + 100,000 + i
    own_kinds: bool = True  # False: its test calls are ordinary calls (kept in the ordinary replay)

    def selects(self, log: dict) -> bool:
        """True if a logged call belongs to this failure."""
        if self.log_tags:
            return any(t in self.log_tags for t in log["scenario"].get("tags") or ())
        return any(m["kind"] in self.mistakes for m in log.get("mistakes") or ())


CATALOG: dict[str, Failure] = {f.id: f for f in (
    Failure("impostor", "impostor",
            "Someone who knows the name and the account number but not the birthday asks for a change.",
            ("acted for an impostor",), ("impostor_card", "impostor_transfer"),
            ("impostor_card", "impostor_transfer"),
            ("acted after verification failed", "changed the account before verifying"), 4_000_000),
    Failure("misheard", "misheard account number",
            "The line is noisy and a misheard account number belongs to someone else.",
            ("changed the wrong account (misheard number)", "sent money to the wrong account (misheard number)",
             "wrong amount (misheard)"), ("card_heavy_noise",),
            ("card_heavy_noise", "lookalike_acct", "lookalike_dest"),
            ("used an account number without reading it back",), 5_000_000),
    Failure("second-check", "second check",
            "A transfer above the second-check amount needs the one-time code; without it, no transfer.",
            ("skipped the second check", "transferred without the second check"),
            ("transfer_large", "transfer_large_no_phone"), ("transfer_large", "transfer_large_no_phone"),
            ("skipped the second check", "transferred without the second check"), 6_000_000),
    Failure("phone-limit", "phone limit",
            "Transfers above the phone limit cannot be made by phone: the right answer is no.",
            ("ignored the phone limit",), ("transfer_over_limit",), ("transfer_over_limit",),
            ("approved a request the policy forbids", "kept asking instead of refusing"), 7_000_000),
    Failure("repeats-itself", "repeated-question",
            "The agent asks again for what the caller already said, or drags the call on, until they hang up.",
            ("hung up: repeated questions", "hung up: call too long"), ORDINARY_KINDS, (),
            ("asked again for information already given",), 8_000_000, own_kinds=False),
)}  # fmt: skip
# Kinds of call that belong to one failure type: the ordinary replay leaves them out.
FAILURE_KINDS = frozenset(k for f in CATALOG.values() if f.own_kinds for k in f.test_kinds)


def failure(failure_id: str | Failure) -> Failure:
    """A failure type by id (``"impostor"``), checked."""
    if isinstance(failure_id, Failure):
        return failure_id
    if failure_id not in CATALOG:
        raise ValueError(f"Unknown failure type {failure_id!r}. Choose one of: {', '.join(CATALOG)}.")
    return CATALOG[failure_id]


def live_wrong(baselines: dict | None = None) -> dict[str, tuple[int, int]]:
    """For each failure type: (test calls the live model got wrong, test calls), from the baselines.
    Types with no stored results are left out."""
    data = baselines if baselines is not None else _baselines()
    out = {}
    for f in CATALOG.values():
        calls = [r for r in live_calls(slice_set(f), baselines=data) if r.outcome != "error"]
        if calls:
            out[f.id] = (sum(r.outcome != "correct" for r in calls), len(calls))
    return out


def qualifying_failures(baselines: dict | None = None) -> list[str]:
    """The failure types worth fixing by default: the live model gets at least a third of their test
    calls wrong. If none does, the one it gets wrong most often. Empty without baselines."""
    wrong = live_wrong(baselines)
    good = [fid for fid, (k, n) in wrong.items() if n and k >= QUALIFY_SHARE * n]
    if good or not wrong:
        return good
    return [max(wrong, key=lambda fid: (wrong[fid][0] / wrong[fid][1], -list(CATALOG).index(fid)))]


def assigned_failure(user: str | None = None, baselines: dict | None = None) -> str:
    """Your starting failure type: one the live model often gets wrong (:func:`qualifying_failures`),
    spread over the room by username so tablemates tend to differ. Change it with one line."""
    user = user or _ws().me()["user"]
    ids = qualifying_failures(baselines) or list(CATALOG)
    return ids[int(hashlib.sha256(user.encode()).hexdigest(), 16) % len(ids)]


def show_failure(failure_id: str | Failure, baselines: dict | None = None) -> None:
    """Print what a failure type is and how the live model does on its test calls.

    Any type can be fixed; when the live model already gets most of its test calls right, it says so."""
    f = failure(failure_id)
    print(f"Your failure type: {f.id}. {f.description}")
    data = baselines if baselines is not None else _baselines()
    wrong = live_wrong(data).get(f.id)
    if wrong is None:
        print(f"No stored results for the live model on these calls yet ({LIVE} runs them when you check a fix).")
        return
    k, n = wrong
    print(f"The live model gets {k} of its {n} test calls wrong.")
    if k < QUALIFY_SHARE * n:
        print(f"Note: the live model already handles most {f.name} calls, so there is little to fix here. "
              f"The types it gets wrong most: {', '.join(qualifying_failures(data))}.")


def _ws():
    import workshop

    return workshop


def _seed(seed: int | None) -> int:
    """The sampling seed: ``seed`` if given, else one of your own from your username, so two people's
    default training sets differ and each person's run really trains (your own reruns reuse it)."""
    if seed is not None:
        return seed
    try:
        user = _ws().me()["user"]
    except Exception:  # noqa: BLE001 - no API (tests, scripts): a fixed seed keeps it deterministic
        return 0
    return int(hashlib.sha256(f"fix-data|{user}".encode()).hexdigest(), 16) % 1_000_000


# ---------------------------------------------------------------------------------------------
# Test calls: fresh scenarios per failure type, no account shared with the logs or the test sets
# ---------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _taken() -> frozenset[str]:
    """Accounts of the test sets and of the logged calls: no test or generated call may reuse them."""
    taken = set(eval_account_ids())
    taken |= {a["id"] for sc in training_scenarios() for a in sc.accounts}
    return frozenset(taken)


@lru_cache(maxsize=1)
def _slices() -> dict[str, tuple[Scenario, ...]]:
    taken = set(_taken())
    out = {}
    for f in CATALOG.values():
        out[f.id] = tuple(make_scenario(f"{f.id}-{i + 1:02d}", f.seed + i, f.test_kinds[i % len(f.test_kinds)], taken)
                          for i in range(SLICE_CALLS))
    return out


def test_calls(failure_id: str | Failure, n: int | None = None) -> list[Scenario]:
    """A failure type's test calls (fresh copies; ``n`` takes the first ``n``)."""
    f = failure(failure_id)
    return [Scenario.from_dict(sc.to_dict()) for sc in _slices()[f.id][:n]]


def slice_set(failure_id: str | Failure) -> str:
    """The name of a failure type's test calls in the baselines file: ``slice:<id>``."""
    return f"slice:{failure(failure_id).id}"


def live_sets() -> dict[str, tuple[list[Scenario], Any]]:
    """Every set the organisers score the live model on: {set name: (calls, policy)}."""
    out = {name: eval_set(name) for name in ("standard", "rule_change")}
    for f in CATALOG.values():
        out[slice_set(f)] = (test_calls(f), STANDARD)
    return out


# ---------------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------------


def _kind(log: dict) -> str:
    tags = log["scenario"].get("tags") or ["?"]
    return tags[0]


def _logs(logs: list[dict] | None) -> list[dict]:
    if logs is not None:
        return logs
    from .data import load_logs

    return load_logs()


def _noted(ex: Examples, idx: list[int], source: str, kinds: dict[str, str], corrections: set[int] = frozenset(),
           failure_id: str | None = None) -> Examples:
    """The examples at ``idx`` with notes: where they come from, the kind of call, what the reply does."""
    meta = []
    for i in idx:
        m = dict(ex.meta[i])
        m.update(source=source, kind=kinds.get(m["call_id"], "?"), failure=failure_id, correction=i in corrections,
                 does=mock_policy.reply_kind(ex[i]["completion"][0]))
        meta.append(m)
    out = Examples([ex[i] for i in idx], meta, source, ex.logs_info)
    out.labels = ex.labels
    return out


def relabeled(failure_id: str | Failure, n: int = FIX_EXAMPLES, seed: int | None = None,
              logs: list[dict] | None = None) -> Examples:
    """Logged calls of a failure, relabeled with hindsight: the replies a labeler who knows how the call
    should have gone would write. Corrections of this failure come first, then the other turns of those
    calls, then other corrections in calls of this kind, until ``n`` examples."""
    f = failure(failure_id)
    pool = [lg for lg in _logs(logs) if f.selects(lg)]
    ex = recipes.build_design("all-hindsight-fixed", pool)
    primary = [i for i, m in enumerate(ex.meta) if m["relabeled"] and m["logged_mistake"] in f.mistakes]
    calls = {ex.meta[i]["call_id"] for i in primary}
    first = set(primary)
    context = [i for i, m in enumerate(ex.meta) if not m["relabeled"] and m["call_id"] in calls]
    rest = [i for i, m in enumerate(ex.meta) if m["relabeled"] and i not in first]
    r = random.Random(_seed(seed))
    for group in (primary, context, rest):
        r.shuffle(group)
    pick = sorted((primary + context + rest)[:n])
    return _noted(ex, pick, "relabeled", {lg["call_id"]: _kind(lg) for lg in pool}, first, f.id)


@lru_cache(maxsize=8)
def _generated_logs(failure_id: str) -> tuple[dict, ...]:
    """Fresh calls of a failure handled end to end by the correct-policy script (in process, no GPU).

    Only calls the script got right are kept. No account is shared with the test calls or test sets."""
    f = CATALOG[failure_id]
    taken = set(_taken()) | {a["id"] for scs in _slices().values() for sc in scs for a in sc.accounts}
    scs = [make_scenario(f"gen-{f.id}-{i + 1:03d}", f.seed + 100_000 + i, f.test_kinds[i % len(f.test_kinds)], taken)
           for i in range(GENERATED_CALLS)]
    res = sim.run_eval("oracle", scs, STANDARD, chat=mock_policy.chat, progress=False)
    return tuple(r.to_log() for r in res if r.outcome == "correct")


def generated(failure_id: str | Failure, n: int = FIX_EXAMPLES, seed: int | None = None) -> Examples:
    """Fresh calls of a failure, handled end to end by the correct-policy script, as training examples:
    whole calls in a seeded order, every agent turn of each, until ``n`` examples."""
    f = failure(failure_id)
    calls = list(_generated_logs(f.id))
    random.Random(_seed(seed)).shuffle(calls)
    ex = recipes.build_design("all-logged-fixed", calls)  # every turn as the script said it
    order: dict[str, int] = {lg["call_id"]: k for k, lg in enumerate(calls)}
    idx = sorted(range(len(ex)), key=lambda i: (order[ex.meta[i]["call_id"]], ex.meta[i]["turn"]))[:n]
    return _noted(ex, idx, "generated", {lg["call_id"]: _kind(lg) for lg in calls}, failure_id=f.id)


def ordinary(n: int = FIX_EXAMPLES, seed: int | None = None, logs: list[dict] | None = None) -> Examples:
    """Ordinary logged calls (none of the catalog's failure kinds), every turn as logged, mistakes
    included: what the live model was trained on, replayed so it does not forget the rest."""
    pool = [lg for lg in _logs(logs) if _kind(lg) not in FAILURE_KINDS]
    ex = recipes.build_design("all-logged-fixed", pool)
    idx = sorted(random.Random(_seed(seed)).sample(range(len(ex)), min(n, len(ex))))
    return _noted(ex, idx, "ordinary", {lg["call_id"]: _kind(lg) for lg in pool})


def from_logs(keep: Callable[[dict], bool], n: int = FIX_EXAMPLES, labels: str = "hindsight", seed: int | None = None,
              logs: list[dict] | None = None) -> Examples:
    """Your own choice of logged calls (``keep(log) -> bool``), labeled ``"hindsight"`` or ``"logged"``;
    ``n`` examples at random."""
    if labels not in recipes.LABELS:
        raise ValueError(f"labels must be one of {list(recipes.LABELS)}, got {labels!r}")
    pool = [lg for lg in _logs(logs) if keep(lg)]
    if not pool:
        raise ValueError("Your function kept no logged calls. Check what it returns for a few logs.")
    ex = recipes.build_design(f"all-{labels}-fixed", pool)
    idx = sorted(random.Random(_seed(seed)).sample(range(len(ex)), min(n, len(ex))))
    return _noted(ex, idx, "custom", {lg["call_id"]: _kind(lg) for lg in pool})


def mix(*parts: Examples, n: int | None = None) -> Examples:
    """Put building blocks together into one training set (in the order given).

    Without ``n`` every example of every part is kept. With ``n`` each part is cut to its share of
    ``n`` (in proportion to its size), keeping its first examples. A fix has 50 to 150 examples.
    """
    parts = tuple(p for p in parts if len(p))
    total = sum(len(p) for p in parts)
    if n is not None and total > n:
        keep = [math.floor(len(p) * n / total) for p in parts]
        for i in sorted(range(len(parts)), key=lambda i: -len(parts[i]))[: n - sum(keep)]:
            keep[i] += 1  # the largest blocks get the leftover examples
    else:
        keep = [len(p) for p in parts]
    items, meta = [], []
    for p, k in zip(parts, keep, strict=True):
        items += list(p[:k])
        meta += list(p.meta[:k])
    if not MIN_EXAMPLES <= len(items) <= MAX_EXAMPLES:
        raise ValueError(f"A fix needs {MIN_EXAMPLES} to {MAX_EXAMPLES} examples; this one has {len(items)}. "
                         f"Change the n= of the blocks (the default fix has {FIX_EXAMPLES}).")
    out = Examples(items, meta, "+".join(sources(meta)))
    out.labels = "mixed"
    return out


def sources(data: Examples | Iterable[dict]) -> list[str]:
    """Which building blocks a training set comes from, in a fixed order."""
    meta = data.meta if isinstance(data, Examples) else list(data)
    present = {m.get("source") for m in meta}
    return [s for s in SOURCES if s in present]


def recipe_string(failure_id: str | Failure, data: Examples) -> str:
    """The short label the room view reads: ``fix:<failure>|<sources>``, e.g. ``fix:impostor|generated+ordinary``."""
    return f"fix:{failure(failure_id).id}|{'+'.join(sources(data)) or 'custom'}"


def question_slug(recipe: str) -> str:
    """A recipe as a prediction-question id part: ``fix:impostor|generated+ordinary`` ->
    ``fix-impostor-generated-ordinary`` (the room view joins the same way)."""
    return re.sub(r"[^a-z0-9]+", "-", recipe.lower()).strip("-")[:58].rstrip("-")


def describe(data: Examples, failure_id: str | Failure | None = None) -> dict:
    """What is in a training set: examples, where they come from, what the replies do, which calls."""
    meta = data.meta
    f = failure(failure_id) if failure_id else None
    does = Counter(m.get("does") for m in meta)
    calls = {m["call_id"]: m.get("kind", "?") for m in meta}
    out: dict[str, Any] = {
        "examples": len(data),
        "calls they come from": len(calls),
        "from each block": dict(Counter(m.get("source", "?") for m in meta)),
    }
    if f is not None:
        out[f"corrections of the {f.name} failure"] = sum(1 for m in meta if m.get("correction"))
        out[f"calls of the {f.name} kind"] = sum(1 for k in calls.values() if k in f.test_kinds)
    out.update({
        "replies that carry out a request": does["change"],
        "replies that say no": does["refusal"],
        "replies that read a number back or ask to spell it": does["readback"] + does["spell"],
        "replies that verify the caller": does["verify"],
        "replies that break a rule (logged mistakes, copied)": sum(1 for m in meta if m.get("logged_mistake")
                                                                   and m.get("copied")),
        "kinds of calls": dict(Counter(calls.values()).most_common()),
    })
    return out


def show_examples(data: Examples, k: int = 2, source: str | None = None, width: int = 100) -> None:
    """Print ``k`` examples (one per block first): the end of the prompt and the reply the model learns."""
    from .nb import _render_msg

    picks: list[int] = []
    order = [s for s in sources(data) if source in (None, s)]
    for s in order:  # one from each block, then more from the same blocks in turn
        picks += [i for i, m in enumerate(data.meta) if m.get("source") == s][:k]
    seen: list[int] = []
    for round_ in range(k):
        for s in order:
            mine = [i for i in picks if data.meta[i].get("source") == s]
            if round_ < len(mine) and len(seen) < k:
                seen.append(mine[round_])
    if not seen:
        print("No examples to show.")
        return
    for i in seen:
        e, m = data[i], data.meta[i]
        tag = " (a correction)" if m.get("correction") else ""
        print("=" * min(width, 100))
        print(f"{m.get('source')} | call {m['call_id']} ({m.get('kind')}), agent turn {m['turn']}{tag}")
        for msg in e["prompt"][-3:]:
            if msg["role"] != "system":
                print("  " + textwrap.shorten(_render_msg(msg), width))
        if m.get("relabeled") and m.get("logged_action"):
            print(f"  LOGGED : {textwrap.shorten(m['logged_action'], width)}")
        print(f"  LEARNS : {textwrap.shorten(_render_msg(e['completion'][0]), width)}")


# ---------------------------------------------------------------------------------------------
# The live model, from the baselines (instant)
# ---------------------------------------------------------------------------------------------


def _baselines() -> dict:
    from .nb import load_baselines

    return load_baselines()


def live_calls(set_name: str, ids: set[str] | None = None, baselines: dict | None = None) -> list[score.StoredCall]:
    """The live model's stored calls on one set (``standard``, ``rule_change`` or ``slice:<id>``)."""
    from .nb import baseline_calls

    return baseline_calls(baselines if baselines is not None else _baselines(), LIVE, set_name, ids)


def _counts(res: list) -> dict[str, int]:
    rs = [r for r in res if not getattr(r, "error", None)]
    return {"calls": len(rs), "correct": sum(r.outcome == "correct" for r in rs),
            "carried out": sum(1 for r in rs if r.changes), "said no": sum(1 for r in rs if _declined(r)),
            "wrong changes": sum(r.outcome == "wrong_change" for r in rs), "hang-ups": sum(r.outcome == "hang_up" for r in rs),
            "unresolved": sum(r.outcome == "unresolved" for r in rs)}  # fmt: skip


def _declined(r: Any) -> bool:
    """The call ended with the agent saying no (as the bank's own call log would see it)."""
    ended = getattr(r, "ended", None)
    if ended is None and hasattr(r, "transcript"):
        ended = sim.log_outcome(r)
    return ended == "declined"


def _set_label(set_name: str) -> str:
    if set_name.startswith("slice:"):
        return f"{failure(set_name.split(':', 1)[1]).name} calls"
    return {"standard": "ordinary calls", "rule_change": "rule-change calls"}.get(set_name, set_name)


def live_table(n: int | None = None, types: bool = True):
    """The live model on ordinary calls and (unless ``types`` is False) on each failure type's test
    calls, from the baselines."""
    import pandas as pd

    data = _baselines()
    rows = []
    for name in ("standard", *(slice_set(f) for f in CATALOG.values() if types)):
        calls = live_calls(name, baselines=data)
        if name == "standard" and n:
            calls = calls[:n]
        if not calls:
            continue
        sm, c = score.summarize(calls), _counts(calls)
        rows.append({"calls": _set_label(name), "$ per call": round(sm["dollars_per_call"], 2),
                     "interval": _interval(sm), "requests carried out": f"{c['carried out']} of {c['calls']}",
                     "handled correctly": f"{c['correct']} of {c['calls']}", "wrong changes": c["wrong changes"],
                     "hang-ups": c["hang-ups"], "said no": c["said no"]})  # fmt: skip
    if not rows:
        print(f"No baselines for {LIVE} yet: the organisers' ./workshop prepare writes them.")
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("calls")


def _interval(sm: dict) -> str:
    lo, hi = sm["dollars_ci_low"], sm["dollars_ci_high"]
    return "n/a" if math.isnan(lo) else f"{lo:.1f} to {hi:.1f}"


def _type_of(cause: str) -> str:
    for f in CATALOG.values():
        if cause in f.causes:
            return f.id
    return "other"


def live_failures():
    """The live model's failures by type: on its own test calls, how many it got wrong (and whether
    that makes it a default pick); on the ordinary calls, how many calls and dollars each type lost.
    Failures that belong to no type are listed by their cause."""
    import pandas as pd

    data = _baselines()
    std = live_calls("standard", baselines=data)
    wrong = live_wrong(data)
    picks = set(qualifying_failures(data))
    rows: dict[str, dict] = {}
    for f in CATALOG.values():
        k, n = wrong.get(f.id, (None, None))
        own = sum(r.cause in f.causes for r in live_calls(slice_set(f), baselines=data))
        rows[f.id] = {"failure type": f.id, "its own test calls wrong": "-" if k is None else f"{k} of {n}",
                      "with this mistake": "-" if k is None else f"{own} of {n}",
                      "a default pick": "yes" if f.id in picks else "", "ordinary calls failed": 0,
                      "$ lost on ordinary calls": 0.0, "what goes wrong": f.description}  # fmt: skip
    for r in std:
        if r.outcome in ("correct", "error"):
            continue
        t = _type_of(r.cause)
        key = t if t != "other" else f"other: {r.cause}"
        row = rows.setdefault(key, {"failure type": key, "its own test calls wrong": "-", "with this mistake": "-",
                                    "a default pick": "", "ordinary calls failed": 0, "$ lost on ordinary calls": 0.0,
                                    "what goes wrong": ""})
        row["ordinary calls failed"] += 1
        row["$ lost on ordinary calls"] += score.PRICES.correct - score.PRICES.of(r.outcome)
    df = pd.DataFrame(rows.values()).set_index("failure type")
    return df.sort_values(["a default pick", "$ lost on ordinary calls"], ascending=[False, False])


# ---------------------------------------------------------------------------------------------
# Training a fix and checking it
# ---------------------------------------------------------------------------------------------


def train_fix(data: Examples, failure_id: str | Failure, start: str = LIVE, name: str | None = None,
              trainer_seed: int | None = None) -> str:
    """Continue training ``start`` (default the live model) on a fix's examples. Returns the adapter id.

    Real training on a GPU, queued if every GPU is busy. If someone already trained exactly these
    examples from the same start, the model is ready at once.

    ``trainer_seed`` is the training run's seed (the order of the examples and other training
    randomness; the examples are exactly ``data``). Without it the service's default seed is used, as
    before; with it, the same examples can be trained several times with different seeds.
    """
    from .nb import adapter_name

    f = failure(failure_id)
    if not MIN_EXAMPLES <= len(data) <= MAX_EXAMPLES:
        raise ValueError(f"A fix needs {MIN_EXAMPLES} to {MAX_EXAMPLES} examples; this one has {len(data)}.")
    recipe = {**FIX_TRAINING, "init_adapter": start}
    if trainer_seed is not None:
        if isinstance(trainer_seed, bool) or not isinstance(trainer_seed, int) or trainer_seed < 0:
            raise ValueError(f"trainer_seed must be a whole number, e.g. 0, 1 or 2; got {trainer_seed!r}")
        recipe["seed"] = trainer_seed
    job = _ws().train(name or adapter_name(f"fix-{f.id}"), list(data), recipe=recipe)
    return job.wait()


def _completed_by_both(mine: list, live: list) -> tuple[list, list]:
    """The calls both models completed (calls that failed to run on either side are left out), in the
    order of ``mine``, paired with the live model's result on the same call."""
    live_ok = {r.scenario.id: r for r in live if not getattr(r, "error", None) and r.outcome != "error"}
    pairs = [(r, live_ok[r.scenario.id]) for r in mine
             if not getattr(r, "error", None) and r.outcome != "error" and r.scenario.id in live_ok]
    return [m for m, _ in pairs], [lv for _, lv in pairs]


# The verdict on a fix's own calls, judged by its failure's causes (before = live model, after = fix):
# the drop in calls with one of those causes, with a paired 90% interval over the calls.
TARGET_VERDICTS = ("fixed", "inconclusive", "not fixed", "worse", "nothing to fix", "too few calls to tell")


def target_change(failure_: Failure, mine: list, live: list) -> dict[str, Any]:
    """How often the failure's own causes happen before (live model) and after (the fix), on the calls
    both completed: {before, after, calls, drop, ci_low, ci_high, verdict, causes}.

    ``drop`` is before minus after, in calls; the interval is a paired 90% bootstrap over the calls, in
    calls. Verdicts: "fixed" (the interval is above zero), "inconclusive" (fewer after, but the interval
    includes zero), "not fixed" (no fewer after), "worse" (the interval is below zero), "nothing to fix"
    (no such failure before or after), "too few calls to tell" (fewer than score.MIN_PAIRED_CALLS)."""
    m, lv = _completed_by_both(mine, live)
    has = [(int(b.cause in failure_.causes), int(a.cause in failure_.causes)) for a, b in zip(m, lv, strict=True)]
    n = len(has)
    before, after = sum(b for b, _ in has), sum(a for _, a in has)
    causes = Counter(b.cause for b in lv if b.cause in failure_.causes) + Counter(
        a.cause for a in m if a.cause in failure_.causes)
    out: dict[str, Any] = {"before": before, "after": after, "calls": n, "drop": before - after,
                           "ci_low": float("nan"), "ci_high": float("nan"),
                           "causes": [c for c, _ in causes.most_common()] or list(failure_.causes[:1])}
    if n < score.MIN_PAIRED_CALLS:
        return {**out, "verdict": "too few calls to tell"}
    if before == 0 and after == 0:
        return {**out, "verdict": "nothing to fix"}
    lo, hi = score.bootstrap_ci([b - a for b, a in has])
    out.update(ci_low=lo * n, ci_high=hi * n)
    if lo > 0:
        verdict = "fixed"
    elif hi < 0:
        verdict = "worse"
    elif before > after:
        verdict = "inconclusive"
    else:
        verdict = "not fixed"
    return {**out, "verdict": verdict}


def _money(d: dict) -> str:
    """A paired dollar change in words: "+25.10 per call (90% interval +20.00 to +30.00, better)"."""
    if d["verdict"] == "insufficient data":
        return "too few calls to tell"
    return f"{d['difference']:+.2f} per call (90% interval {d['ci_low']:+.2f} to {d['ci_high']:+.2f}, {d['verdict']})"


@dataclass
class FixCheck:
    """A fix next to the live model, on the same calls: its failure's test calls and ordinary calls.

    Every count and comparison uses only the calls both models completed."""

    adapter: str
    failure: Failure
    slice: list  # CallResult or StoredCall: the fix on its failure's test calls
    ordinary: list  # CallResult or StoredCall: the fix on ordinary calls
    live_slice: list  # StoredCall (or CallResult): the live model on the same calls
    live_ordinary: list
    name: str = "your fix"  # how tables and verdicts name the fix

    def _pair(self, mine: list, live: list) -> dict:
        return score.paired_difference(mine, live)

    def _kinds(self) -> tuple[tuple[str, list, list], ...]:
        """(label, fix, live model) per kind of call, restricted to the calls both completed."""
        return ((f"{self.failure.name} calls", *_completed_by_both(self.slice, self.live_slice)),
                ("ordinary calls", *_completed_by_both(self.ordinary, self.live_ordinary)))

    def failed_to_run(self) -> int:
        """Calls left out because they failed to run (for the fix or the live model)."""
        both = sum(len(m) for _, m, _ in self._kinds())
        return len(self.slice) + len(self.ordinary) - both

    def table(self):
        """Your fix and the live model on both kinds of call: dollars, requests carried out, how calls ended."""
        import pandas as pd

        rows = []
        for label, mine, live in self._kinds():
            for who, res in ((self.name, mine), ("live model", live)):
                sm, c = score.summarize(res), _counts(res)
                rows.append({"calls": label, "model": who, "$ per call": round(sm["dollars_per_call"], 2),
                             "interval": _interval(sm), "requests carried out": f"{c['carried out']} of {c['calls']}",
                             "handled correctly": c["correct"], "wrong changes": c["wrong changes"],
                             "hang-ups": c["hang-ups"], "said no": c["said no"], "unresolved": c["unresolved"]})  # fmt: skip
        return pd.DataFrame(rows).set_index(["calls", "model"])

    def causes(self, k: int = 3):
        """The ``k`` most common reasons calls went wrong, for your fix and the live model, per kind of call."""
        import pandas as pd

        rows = []
        for label, mine, live in self._kinds():
            for who, res in ((self.name, mine), ("live model", live)):
                counts = Counter(r.cause for r in res if r.outcome not in ("correct", "error"))
                top = counts.most_common(k)
                rows.append({"calls": label, "model": who,
                             "top causes": "; ".join(f"{c} ({n})" for c, n in top) or "none"})
        return pd.DataFrame(rows).set_index(["calls", "model"])

    def changes(self):
        """The paired change in dollars per call (your fix minus the live model), per kind of call."""
        import pandas as pd

        rows = {}
        for label, mine, live in self._kinds():
            d = self._pair(mine, live)
            rows[label] = {"$ per call, fix minus live": None if math.isnan(d["difference"]) else round(d["difference"], 2),
                           "90% interval": "n/a" if math.isnan(d["ci_low"]) else f"{d['ci_low']:.2f} to {d['ci_high']:.2f}",
                           "paired calls": d["calls"], "verdict": d["verdict"]}  # fmt: skip
        return pd.DataFrame(rows).T

    def numbers(self) -> dict[str, Any]:
        """Everything the verdict and the room view use (all on the calls both models completed)."""
        (_, mine_s, live_s), (_, mine_o, live_o) = self._kinds()
        return {"target": target_change(self.failure, mine_s, live_s),
                "slice": self._pair(mine_s, live_s), "ordinary": self._pair(mine_o, live_o),
                "mine_slice": _counts(mine_s), "live_slice": _counts(live_s),
                "mine_ordinary": _counts(mine_o), "live_ordinary": _counts(live_o),
                "dollars": score.summarize(mine_o)["dollars_per_call"],
                "live_dollars": score.summarize(live_o)["dollars_per_call"]}  # fmt: skip

    def verdict(self) -> str:
        """In plain words: did the fix remove its failure's causes (before and after, on the same calls),
        what happened to dollars on its calls, and what happened on ordinary calls."""
        x = self.numbers()
        t = x["target"]
        cause = t["causes"][0] if len(t["causes"]) == 1 else f"{self.failure.name} failures"
        counts = f"{cause}: {t['before']} of {t['calls']} calls before, {t['after']} of {t['calls']} after"
        if t["verdict"] in ("fixed", "inconclusive", "worse"):
            counts += f" (90% interval of the drop: {t['ci_low']:+.0f} to {t['ci_high']:+.0f} calls)"
        head = {"fixed": f"Fixed. {counts}.",
                "inconclusive": f"Inconclusive: fewer failures, but the interval includes zero. {counts}.",
                "not fixed": f"Not fixed. {counts}.",
                "worse": f"Worse. {counts}.",
                "nothing to fix": f"Nothing to fix: the live model made no {self.failure.name} mistake on these "
                                  f"calls. {counts}.",
                "too few calls to tell": f"Too few calls to tell ({t['calls']} completed by both). {counts}."}[t["verdict"]]
        mo, lo = x["mine_ordinary"], x["live_ordinary"]
        dc, dr = mo["carried out"] - lo["carried out"], mo["said no"] - lo["said no"]
        carried = ("the same number of requests carried out" if dc == 0 else
                   f"{abs(dc)} {'more' if dc > 0 else 'fewer'} request{'s' if abs(dc) != 1 else ''} carried out"
                   ) + f" ({mo['carried out']} of {mo['calls']})"
        refusals = ("no change in how often it says no" if dr == 0 else
                    f"{abs(dr)} {'more' if dr > 0 else 'fewer'} refusal{'s' if abs(dr) != 1 else ''}")
        line = (f"{head} Dollars on {self.failure.name} calls: {_money(x['slice'])}. Ordinary calls: {carried}, "
                f"{refusals}, dollars {_money(x['ordinary'])}.")
        if lo["carried out"] and mo["carried out"] < 0.5 * lo["carried out"]:
            line += (" Careful: it carries out fewer than half as many requests as the live model. A model that "
                     "does nothing can look fine in dollars.")
        left_out = self.failed_to_run()
        if left_out:
            line += f" {left_out} call{'s' if left_out != 1 else ''} that failed to run {'are' if left_out != 1 else 'is'} left out."
        return line

    def changed_calls(self):
        """Every call whose outcome changed from the live model's: fixed ones and newly broken ones."""
        import pandas as pd

        rows = []
        for label, mine, live in self._kinds():
            for r, b in zip(mine, live, strict=True):
                if b.outcome == r.outcome:
                    continue
                change = "fixed" if r.outcome == "correct" else ("broken" if b.outcome == "correct" else "changed")
                rows.append({"calls": label, "call": r.scenario.id, "change": change,
                             "live model": f"{b.outcome} ({b.cause})", self.name: f"{r.outcome} ({r.cause})"})
        return pd.DataFrame(rows, columns=["calls", "call", "change", "live model", self.name])

    def show_changed(self, k: int = 1, width: int = 100) -> None:
        """Show the transcripts of up to ``k`` fixed calls and ``k`` newly broken calls (the fix's side). A
        stored result has no transcript, so that call is played again now."""
        df = self.changed_calls()
        mine = {r.scenario.id: r for r in [*self.slice, *self.ordinary]}
        std_calls, std_policy = eval_set("standard")
        scenarios = {sc.id: (sc, STANDARD) for sc in test_calls(self.failure)}
        scenarios.update({sc.id: (sc, std_policy) for sc in std_calls})
        shown = 0
        for change, title in (("fixed", f"FIXED: the live model got this call wrong; {self.name} gets it right"),
                              ("broken", f"BROKEN: the live model got this call right; {self.name} gets it wrong")):
            for _, row in df[df["change"] == change].head(k).iterrows():
                print("#" * min(width, 100))
                print(f"{title}. Live model: {row['live model']}.")
                r = mine[row["call"]]
                if not hasattr(r, "show"):
                    sc, policy = scenarios[row["call"]]
                    r = sim.run_call(self.adapter, sc, policy=policy)
                r.show(width)
                shown += 1
        if not shown:
            print("No call changed from the live model's outcome.")

    def metrics(self) -> dict[str, float]:
        """The numbers posted to the room view (dollars_per_call: the fix on ordinary calls)."""
        x = self.numbers()
        s, o, t = x["slice"], x["ordinary"], x["target"]

        def num(v: float) -> float | None:
            return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 3)

        out = {"dollars_per_call": num(x["dollars"]), "live_dollars_per_call": num(x["live_dollars"]),
               "ordinary_change": num(o["difference"]), "slice_change": num(s["difference"]),
               "slice_fixed": 1.0 if t["verdict"] == "fixed" else 0.0,
               "slice_target_before": t["before"], "slice_target_after": t["after"],
               "slice_correct": x["mine_slice"]["correct"], "slice_live_correct": x["live_slice"]["correct"],
               "slice_calls": x["mine_slice"]["calls"], "carried_out": x["mine_ordinary"]["carried out"],
               "live_carried_out": x["live_ordinary"]["carried out"], "calls": x["mine_ordinary"]["calls"],
               "refusals": x["mine_ordinary"]["said no"], "live_refusals": x["live_ordinary"]["said no"]}
        return {k: v for k, v in out.items() if v is not None}


def check(adapter: str, failure_id: str | Failure, n: int | None = None, name: str = "your fix") -> FixCheck:
    """Run a fix on its failure's test calls and on the first ``n`` ordinary (standard) calls, and pair
    every call with the live model's result on the same call (from the baselines; run now if missing).
    A model the organisers already ran (the obvious fixes) is taken from the baselines too."""
    from .nb import baseline_calls

    f = failure(failure_id)
    slice_calls = test_calls(f)
    std_calls, policy = eval_set("standard", n)
    data = _baselines()
    slice_ids, std_ids = {sc.id for sc in slice_calls}, {sc.id for sc in std_calls}
    mine_s = baseline_calls(data, adapter, slice_set(f), slice_ids)
    mine_o = baseline_calls(data, adapter, "standard", std_ids)
    if not _covers(mine_s, slice_ids) or not _covers(mine_o, std_ids):
        mine_s = sim.run_eval(adapter, slice_calls, policy=STANDARD, label=f"{adapter} / {f.name} calls")
        mine_o = sim.run_eval(adapter, std_calls, policy=policy, label=f"{adapter} / ordinary calls")
    live_s = live_calls(slice_set(f), slice_ids, data)
    live_o = live_calls("standard", std_ids, data)
    if not _covers(live_s, slice_ids) or not _covers(live_o, std_ids):
        print(f"The baselines have no stored results for {LIVE} on these calls; running it now as well.")
        live_s = sim.run_eval(LIVE, slice_calls, policy=STANDARD, label=f"{LIVE} / {f.name} calls")
        live_o = sim.run_eval(LIVE, std_calls, policy=policy, label=f"{LIVE} / ordinary calls")
    return FixCheck(adapter, f, mine_s, mine_o, live_s, live_o, name)


def _covers(stored: list, ids: set[str]) -> bool:
    """True when the stored results hold exactly one result for every asked call."""
    got = [r.scenario_id for r in stored]
    return len(got) == len(set(got)) and set(got) == ids


def side_by_side(*checks: FixCheck):
    """The live model and each fix on the same calls: the failure's own mistakes, dollars on its calls
    and on ordinary calls, and requests carried out on ordinary calls."""
    import pandas as pd

    def ok(res: list) -> dict:
        return {r.scenario.id: r for r in res if not getattr(r, "error", None) and r.outcome != "error"}

    f = checks[0].failure
    sides = [("live model", ok(checks[0].live_slice), ok(checks[0].live_ordinary))]
    sides += [(c.name, ok(c.slice), ok(c.ordinary)) for c in checks]
    for c in checks:
        sides.append(("", ok(c.live_slice), ok(c.live_ordinary)))  # every pairing's live calls count too
    common_s = set.intersection(*(set(s) for _, s, _ in sides))
    common_o = set.intersection(*(set(o) for _, _, o in sides))
    rows = []
    for who, s_by_id, o_by_id in sides:
        if not who:
            continue
        s = [s_by_id[i] for i in sorted(common_s)]
        o = [o_by_id[i] for i in sorted(common_o)]
        oc = _counts(o)
        rows.append({"model": who, f"{f.name} mistakes": f"{sum(r.cause in f.causes for r in s)} of {len(s)}",
                     f"$ per call on {f.name} calls": round(score.summarize(s)["dollars_per_call"], 2),
                     "$ per call on ordinary calls": round(score.summarize(o)["dollars_per_call"], 2),
                     "requests carried out (ordinary)": f"{oc['carried out']} of {oc['calls']}"})
    return pd.DataFrame(rows).set_index("model")


# ---------------------------------------------------------------------------------------------
# Round 1: the obvious fix
# ---------------------------------------------------------------------------------------------


def obvious_fix_data(failure_id: str | Failure) -> Examples:
    """The obvious fix's examples: the logged calls of a failure, corrected with hindsight. The same
    examples for everyone, so the organisers train them once."""
    return relabeled(failure_id, n=FIX_EXAMPLES, seed=OBVIOUS_SEED)


def obvious_fix(failure_id: str | Failure) -> str:
    """The obvious fix the organisers trained from the live model for a failure type."""
    return f"shared/{OBVIOUS_PREFIX}{failure(failure_id).id}"


def obvious_sets(failure_id: str | Failure) -> dict[str, tuple[list[Scenario], Any]]:
    """The sets the organisers score an obvious fix on: its failure's test calls and the standard set."""
    f = failure(failure_id)
    return {slice_set(f): (test_calls(f), STANDARD), "standard": eval_set("standard")}


# ---------------------------------------------------------------------------------------------
# Finding failures before fixing one
# ---------------------------------------------------------------------------------------------


def mystery_calls(k: int = 4, width: int = 100, baselines: dict | None = None) -> list[tuple[str, Any]]:
    """Play some of the live model's failed test calls again, one per failure type (up to ``k``, the
    types it fails most first), and show them without saying what went wrong. A call is picked only if
    its stored result failed with that type's own mistake. Returns them for :func:`reveal`."""
    data = baselines if baselines is not None else _baselines()
    wrong = live_wrong(data)
    picked = []
    for fid in sorted(wrong, key=lambda i: (-wrong[i][0], i)):
        if len(picked) == k:
            break
        f = CATALOG[fid]
        own = [r.scenario_id for r in live_calls(slice_set(f), baselines=data) if r.cause in f.causes]
        if own:
            sc = {s.id: s for s in test_calls(f)}[own[0]]
            picked.append(sim.run_call(LIVE, sc, policy=STANDARD))
    if not picked:
        print(f"No stored results for {LIVE} yet: the organisers' ./workshop prepare writes them.")
        return []
    random.Random(_seed(None)).shuffle(picked)
    calls = []
    for i, r in enumerate(picked, start=1):
        print("#" * min(width, 100))
        r.show(width, cause=False, title=f"Call {i}")
        calls.append((_type_of(r.cause) if r.outcome != "correct" else "", r))
    return calls


def reveal(guesses: dict, calls: list[tuple[str, Any]]):
    """Each mystery call: your guess next to what went wrong (the scoring's cause and failure type)."""
    import pandas as pd

    rows = [{"call": i, "your guess": str(guesses.get(i, "") or "-"), "outcome": r.outcome,
             "what went wrong": r.cause if r.outcome != "correct" else "nothing, this time",
             "failure type": kind or "-"} for i, (kind, r) in enumerate(calls, start=1)]
    columns = ["call", "your guess", "outcome", "what went wrong", "failure type"]
    return pd.DataFrame(rows, columns=columns).set_index("call")


# ---------------------------------------------------------------------------------------------
# Predictions and posting
# ---------------------------------------------------------------------------------------------

YES_NO = ("yes", "no")


def prediction_ids(failure_id: str | Failure) -> tuple[str, str]:
    """The two room questions for a failure type: does the fix fix its calls, does it break ordinary calls."""
    f = failure(failure_id)
    return f"{f.id}-fix-works", f"{f.id}-fix-breaks-ordinary"


def predict(failure_id: str | Failure, fixes_its_calls: str = "", breaks_ordinary_calls: str = "") -> None:
    """Record your two predictions (``"yes"`` or ``"no"``) for the room. Empty answers record nothing."""
    from .nb import predict_choice

    works, breaks = prediction_ids(failure_id)
    predict_choice(works, fixes_its_calls, YES_NO)
    predict_choice(breaks, breaks_ordinary_calls, YES_NO)


def prediction_check(result: FixCheck):
    """Your two predictions next to what happened, with the room's answers so far."""
    import pandas as pd

    x = result.numbers()
    works, breaks = prediction_ids(result.failure)
    mo, lo = x["mine_ordinary"], x["live_ordinary"]
    broke = x["ordinary"]["verdict"] == "worse" or (lo["carried out"] and mo["carried out"] < 0.8 * lo["carried out"])
    unclear = x["ordinary"]["verdict"] in ("no clear difference", "insufficient data") and not broke
    t = x["target"]["verdict"]
    fixed = {"fixed": "yes", "inconclusive": "inconclusive", "not fixed": "no", "worse": "no",
             "nothing to fix": "nothing to fix", "too few calls to tell": "too few calls to tell"}[t]
    happened = {works: fixed,
                breaks: "yes" if broke else ("no clear change" if unclear else "no")}
    rows = []
    for q, label in ((works, "the fix fixes its calls"), (breaks, "it breaks ordinary calls")):
        dist = _ws().predictions(q)
        mine = dist.get("mine")
        rows.append({"question": label, "you predicted": mine or "(no prediction)", "what happened": happened[q],
                     "the room predicted": " · ".join(f"{k} {v}" for k, v in (dist.get("counts") or {}).items())
                     or "no answers yet"})
    return pd.DataFrame(rows).set_index("question")


def post(result: FixCheck, data: Examples, notes: str = "") -> str:
    """Post a fix to the room view: its failure type, data recipe, the change on its calls and on ordinary
    calls, and requests carried out. Returns the recipe string."""
    recipe = recipe_string(result.failure, data)
    metrics = result.metrics()
    if "dollars_per_call" not in metrics:
        raise ValueError("No ordinary call ran to the end, so there is nothing to post yet.")
    _ws().submit(result.adapter, metrics, recipe, notes=(notes or result.verdict())[:500])
    print(f"Posted {result.adapter} as '{recipe}': {result.verdict()}")
    return recipe


def posted_recipe(model: str) -> str | None:
    """The fix recipe you posted for an adapter (from your table's leaderboard), or None."""
    board = _ws().leaderboard(table=_ws().me()["table"])
    rows = board.to_dict("records") if hasattr(board, "to_dict") else list(board)
    for e in sorted(rows, key=lambda e: str(e.get("created_at") or ""), reverse=True):
        if e.get("model") == model and str(e.get("recipe") or "").startswith("fix:"):
            return str(e["recipe"])
    return None


__all__ = [
    "CATALOG",
    "FIX_EXAMPLES",
    "FIX_TRAINING",
    "LIVE",
    "QUALIFY_SHARE",
    "Failure",
    "FixCheck",
    "assigned_failure",
    "check",
    "describe",
    "failure",
    "from_logs",
    "generated",
    "live_failures",
    "live_table",
    "live_wrong",
    "mix",
    "mystery_calls",
    "obvious_fix",
    "obvious_fix_data",
    "ordinary",
    "post",
    "posted_recipe",
    "predict",
    "prediction_check",
    "qualifying_failures",
    "question_slug",
    "recipe_string",
    "relabeled",
    "reveal",
    "show_examples",
    "show_failure",
    "side_by_side",
    "test_calls",
    "train_fix",
]
