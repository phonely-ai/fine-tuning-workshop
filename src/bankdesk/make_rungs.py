"""Write the stored results of the ladder's later rungs (``content/data/cached/e16.json`` to ``e20.json``) from the
organisers' call files, in the format :func:`bankdesk.audit.check_to_come` checks:

    python -m bankdesk.make_rungs e16 e17 e18 e19 e20 e21 --runs /path/to/runs [--out content/data/cached]

Every count and paired difference is recomputed from the calls, the way every stored result is (calls paired by
card and trial, 95% bootstrap over cards, 4,000 resamples; :func:`bankdesk.make_cached.difference`). A file is
written only when it passes the check. All of it is simulation on the synthetic bank line.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import audit
from .caller import readbacks
from .data import REPO_DATA
from .make_cached import E10_FILES, compact, difference, difference_callers, numbers, read, write_json
from .make_cached import SOURCES as STORED
from .noise import normalize_id

CELLS = "e18_rungs/cells"
LINE = "Speech recognition also mishears amounts: read every amount back to the caller and get a yes before you use it."
E16 = "e16_rft/exp"
E17 = {1: "a3-e17-14b-s1/exp/e17_calls.jsonl", 2: "a3-e17-14b/exp/e17_calls.jsonl"}  # training seed: its calls
E11_UNTUNED = tuple(f"a3-e11-s{s}/exp/e11_calls.jsonl" for s in (0, 1, 2))  # the untuned 4B, three runs
HAIKU_LOCKED = "e1_haiku/locked_calls.jsonl"
E20 = ("a3-e20-labeller/exp/e20_calls.jsonl", "a3-e20-agree/exp/e20_calls.jsonl")  # R rerun fresh; L and A
E20_REPORT, E20_LOG = "e20_labeller/labels_report.json", "e20_labeller/label.log"
E21 = "e21_rft_rh"  # exp-s0, exp-s1, exp-s2: RL from RH seed 2, one folder per training seed
HAIKU_CALLERS = {"default": "default caller", "unseen caller x3": "unseen", "sealed caller": "sealed caller"}
CALLERS = ("default caller", "unseen", "sealed caller")
SOURCES = {
    "e16": {"file": f"{E16}/eval_calls_*.jsonl, replay.json and train.json; Haiku's {HAIKU_LOCKED}",
            "simulator code": "70798c3 (workshop v2)", "run": "2026-11-30",
            "experiment": "E16, the RL rung: R seed 2 trained one round on its own simulated calls that the ledger "
                          "scored as right (rejection sampling; one data draw, three training seeds), against R seed 2 "
                          "rerun on the same box; E12's 60 fresh large transfers and the locked ordinary set with the "
                          "default and the sealed caller, temperature 0, one trial"},
    "e17": {"file": f"{E17[1]} and {E17[2]}, with the 4B's E10 and E11 calls and Haiku's {HAIKU_LOCKED}",
            "simulator code": "70798c3 (workshop v2)", "run": "2026-11-30",
            "experiment": "E17, the same recipes on a bigger open model: Qwen3-14B trained on R's and RH's data with "
                          "the same draws as E10, training seeds 1 and 2; the locked ordinary set with the default, "
                          "unseen and sealed callers, guards on, one trial per seed, the caller's patience on the 4B's "
                          "clock; against the 4B's stored E10 rows (same seeds) and Haiku 5.5's (three trials)"},
    "e20": {"file": f"{E20[0]}, {E20[1]}, {E20_REPORT} and {E20_LOG}; Haiku's {HAIKU_LOCKED}",
            "simulator code": "70798c3 (workshop v2, branch v2-labeller)", "run": "2026-11-30",
            "experiment": "E20, the frontier model as the labeller: Claude Haiku 5.5 (Claude CLI, effort medium) "
                          "labelled the same 1,500 logged turns as R seed 2 from each whole call, the policy and what "
                          "the agent had heard; the 4B trained on its labels (L) and on the turns where it agrees with "
                          "the rule book (A), training seed 2, E10's settings; the locked ordinary set with the default "
                          "and the sealed caller, one trial, against R seed 2 rerun fresh and Haiku 5.5 acting live "
                          "(three trials)"},
    "e21": {"file": f"{E21}/exp-s0, exp-s1 and exp-s2 (eval_calls_*.jsonl); Haiku's {HAIKU_LOCKED}",
            "simulator code": "70798c3 (workshop v2)", "run": "2026-11-30",
            "experiment": "E21, RL from RH seed 2: E16's method (one round of training on its own simulated calls the "
                          "ledger scored as right, with habit callers among the training callers) continued from RH "
                          "seed 2, three training seeds; E16's 60 large transfers and the locked ordinary set with the "
                          "default, unseen and sealed callers, temperature 0, one trial, against RH seed 2 rerun on "
                          "the same box and Claude Haiku 5.5 acting live (E10's rows, three trials)"},
    "e18": {"file": f"{CELLS}/e18_*.jsonl", "simulator code": "6915e54 (workshop branch v2-rungs)", "run": "2026-11-30",
            "experiment": "E18, the workflow rung: R (the final run's seed 2) and the untuned 4B, each with one prompt "
                          "and every tool or in a three-step workflow, on 60 fresh ordinary cards at the standard mix, "
                          "two trials, guards on, with the default and the unseen caller"},
    "e19": {"file": f"{CELLS}/e19_*.jsonl", "simulator code": "6915e54 (workshop branch v2-rungs)", "run": "2026-11-30",
            "experiment": "E19, the prompt rung: one added prompt line on the look-alike development set (30 transfers "
                          "whose destination or amount is first misheard), two trials, guards on, default caller; Claude "
                          "Haiku 5.5 through the Claude CLI, the 4B models on the event GPU"},
}


def load(runs: Path, exp: str) -> dict[tuple[str, str, str], list[audit.Call]]:
    """The calls of one experiment by (agent, setup or prompt, caller), each summarized for counting and pairing,
    with whether its card has a second request and what the agent read back before the transfer."""
    groups: dict[tuple[str, str, str], list[audit.Call]] = defaultdict(list)
    for path in sorted((runs / CELLS).glob(f"{exp}_*.jsonl")):
        for r in read(path):
            c = compact(r)
            c.tags["second request"] = bool((r.get("scenario") or {}).get("second_request"))
            c.tags["read back amount"], c.tags["read back destination"] = read_backs(r)
            groups[(r["exp_agent"], r["exp_how"], r["exp_caller"])].append(c)
    if not groups:
        raise SystemExit(f"no {exp} calls under {runs / CELLS}")
    return groups


def read_backs(rec: dict) -> tuple[bool, bool]:
    """Before the first transfer_money call (or in the whole call if none): did the agent read back an amount, and
    an account number other than the caller's own, for the caller to check?"""
    own = normalize_id(rec["scenario"]["account_id"])
    amount = dest = False
    for t in rec.get("transcript") or []:
        if t.get("speaker") == "tool" and str(t.get("text", "")).startswith("transfer_money("):
            break
        if t.get("speaker") == "agent":
            ids, _, amounts = readbacks(t.get("text") or "")
            amount |= bool(amounts)
            dest |= any(normalize_id(i) != own for i in ids)
    return amount, dest


def counts(calls: list[audit.Call], metric: str, label: str = "") -> dict:
    """{label, count, of}: eligible callers served of eligible, or calls of the calls that ran."""
    ran = [c for c in calls if c.ran]
    pool = [c for c in ran if c.eligible] if metric == "served" else ran
    return {**({"label": label} if label else {}), "count": int(sum(audit._value(c, metric) for c in pool)),
            "of": len(pool)}


def diff(first: list[audit.Call], second: list[audit.Call], metric: str, callers: bool = False, **extra) -> dict:
    """Second minus first, paired; the keys a ladder cell's difference takes. ``callers``: every seed and trial
    averaged within a caller first (an arm with three trials against arms with one per training seed)."""
    d = (difference_callers if callers else difference)("", first, second, metric)
    return {**extra, "metric": metric, **{k: d[k] for k in ("calls", "mean", "low", "high", "verdict")}}


def row_of(calls: list[audit.Call], label: str) -> dict:
    """A headline row: the numbers of "How much room" for one model."""
    n = numbers(calls)
    return {"label": label, **{k: n[k] for k in ("calls", "eligible", "served", "wrong changes", "hang-ups",
                                                 "invented")}}


def haiku_calls(runs: Path) -> dict[str, list[audit.Call]]:
    """Claude Haiku 5.5 with its best prompt on the locked ordinary set, three trials, by caller."""
    out: dict[str, list[audit.Call]] = defaultdict(list)
    for r in read(runs / HAIKU_LOCKED):
        if r.get("exp_prompt") == "confirm" and r.get("exp_set") == "standard" \
                and r.get("exp_condition") in HAIKU_CALLERS:
            out[HAIKU_CALLERS[r["exp_condition"]]].append(compact(r))
    return out


def refused(rec: dict) -> bool:
    """Did the bank refuse a transfer_money call in this call?"""
    names: dict[Any, str] = {}
    for m in rec.get("messages") or []:
        for tc in m.get("tool_calls") or []:
            names[tc.get("id")] = (tc.get("function") or {}).get("name")
        if m.get("role") == "tool" and names.get(m.get("tool_call_id")) == "transfer_money" \
                and "BLOCKED" in str(m.get("content")):
            return True
    return False


def load_e16(runs: Path) -> dict:
    """E16's evaluation calls by (arm, set, caller, refusal text), the trained seeds of R + RL under one arm with
    their seed; an evaluation started twice by accident counts the first run of each card. With the replay of the
    point of failure, the training data's summary and Haiku's calls."""
    groups: dict[tuple, list[audit.Call]] = defaultdict(list)
    seen: set = set()
    for path in sorted((runs / E16).glob("eval_calls*.jsonl")):
        for r in read(path):
            key = (r["exp_arm"], r["exp_set"], r["exp_caller"], r["exp_refusal"], r["call_id"])
            if key in seen:
                continue
            seen.add(key)
            c, arm = compact(r), r["exp_arm"]
            if arm.startswith("RFT-s"):
                c.seed, arm = int(arm.removeprefix("RFT-s")), "RFT"
            c.tags["refused"] = refused(r)
            groups[(arm, r["exp_set"], r["exp_caller"], r["exp_refusal"])].append(c)
    if not groups:
        raise SystemExit(f"no E16 calls under {runs / E16}")
    return {"calls": groups, "replay": json.loads((runs / E16 / "replay.json").read_text()),
            "train": json.loads((runs / E16 / "train.json").read_text()), "haiku": haiku_calls(runs)}


def e16(d: dict) -> dict:
    """The RL rung: R seed 2 trained on its own calls the ledger scored as right, on the refused transfer (the
    failure it targeted) and on ordinary calls, with the replay at the point of failure as the mechanism."""
    g = d["calls"]
    big_r, big_f = g[("R-s2", "guard", "default", "as-is")], g[("RFT", "guard", "default", "as-is")]
    big_r_line = g[("R-s2", "guard", "default", "sentence")]
    ord_r, ord_f = g[("R-s2", "standard", "default", "as-is")], g[("RFT", "standard", "default", "as-is")]
    sea_r, sea_f = g[("R-s2", "standard", "sealed", "as-is")], g[("RFT", "standard", "sealed", "as-is")]
    seeds = sorted({c.seed for c in big_f})
    per_seed = [counts([c for c in big_f if c.seed == s], "served")["count"] for s in seeds]
    first = sum(not c.tags["refused"] for c in big_f), len(big_f)
    first_r = sum(not c.tags["refused"] for c in big_r), len(big_r)
    replay: dict[str, list[bool]] = defaultdict(list)
    for x in d["replay"]:
        replay[x["arm"]].append(bool(x["retry"]))
    r_retry = replay.pop("R-s2")
    f_retry = {sum(v) for v in replay.values()}, {len(v) for v in replay.values()}
    retry_turns = {t["data"]["retry turns"] for t in d["train"]}
    invented = [counts([c for c in sea_f if c.seed == s], "invented") for s in seeds]
    inv_r = counts(sea_r, "invented")
    inv_d = diff(sea_r, sea_f, "invented")
    trained = (f"each trained seed in {f_retry[0].pop()} of {f_retry[1].pop()}" if len(f_retry[0]) == len(f_retry[1]) == 1
               else "the trained seeds in " + ", ".join(f"{sum(v)} of {len(v)}" for v in replay.values()))
    note = (f"Rewarded only by how its calls ended, it learned to send the code before trying the transfer ({first[0]} "
            f"of {first[1]} calls, R {first_r[0]} of {first_r[1]}) and to try again after a refusal: cut right after "
            f"a passed code check, R tried the transfer again in {sum(r_retry)} of {len(r_retry)} calls, {trained}. "
            f"No logged call shows that step; the only retries it trained on were "
            f"{' or '.join(map(str, sorted(retry_turns)))} of its own sampled ones. Per seed it served "
            f"{', '.join(map(str, per_seed[:-1]))} and {per_seed[-1]} of {len(big_f) // len(seeds)}. The "
            f"volunteered-details break, which this training did not target, stays: values the caller never said in "
            f"{min(x['count'] for x in invented)} to {max(x['count'] for x in invented)} of {invented[0]['of']} "
            f"sealed-caller calls per seed, against {inv_r['count']} for R; pooled, {audit.difference_text(inv_d)}.")
    cell = {
        "failure": "refusal", "who": "R + RL",
        "tried": f"R trained one round on its own simulated calls that the ledger scored as right (rejection "
                 f"sampling, {len(seeds)} training seeds), on {len({c.id for c in big_r})} fresh large transfers with "
                 "the refusal as it is",
        "metric": "served", "before": counts(big_r, "served", "R"), "after": counts(big_f, "served", "R + RL"),
        "difference": no_metric(diff(big_r, big_f, "served")),
        "also": [
            {**diff(big_r_line, big_f, "served"), "before": counts(big_r_line, "served"),
             "after": counts(big_f, "served"), "what": "against R with the one-sentence refusal"},
            {**diff(ord_r, ord_f, "served"), "before": counts(ord_r, "served"), "after": counts(ord_f, "served"),
             "what": "ordinary calls, default caller"},
            {**diff(sea_r, sea_f, "served"), "before": counts(sea_r, "served"), "after": counts(sea_f, "served"),
             "what": "ordinary calls, sealed caller"},
            {**diff(sea_r, sea_f, "wrong changes"), "before": counts(sea_r, "wrong changes"),
             "after": counts(sea_f, "wrong changes"), "what": "ordinary calls, sealed caller"},
            {**diff(sea_r, sea_f, "hang-ups"), "before": counts(sea_r, "hang-ups"), "after": counts(sea_f, "hang-ups"),
             "what": "ordinary calls, sealed caller"},
        ],
        "note": note,
    }
    hk = d["haiku"]["sealed caller"]
    headline = {"set": "ordinary", "condition": "sealed caller",
                "rows": [row_of(sea_f, f"R + RL, {len(seeds)} training seeds")],
                "differences": [
                    {**diff(sea_r, sea_f, "served"), "what": "R + RL minus R seed 2 (its starting point, rerun with it)"},
                    {**diff(hk, sea_f, "served", callers=True),
                     "what": "R + RL minus Claude Haiku 5.5 (its three trials averaged within a caller)"}]}
    cost = audit.read_cached("cost.json") or {}
    calls = (cost.get("prices") or {}).get("4b calls per gpu hour")
    seed_of = {f"RFT-s{s}": s for s in seeds}
    mechanism = {
        "served by seed": {"before": {"label": "R", **counts(big_r, "served")},
                           "after": [{"label": f"seed {s}", **counts([c for c in big_f if c.seed == s], "served")}
                                     for s in seeds]},
        "replay": {"before": {"label": "R", "count": sum(r_retry), "of": len(r_retry)},
                   "after": [{"label": f"seed {seed_of.get(arm, arm)}", "count": sum(v), "of": len(v)}
                             for arm, v in sorted(replay.items())]},
        "code first": {"before": {"label": "R", "count": first_r[0], "of": first_r[1]},
                       "after": {"label": "R + RL", "count": first[0], "of": first[1]}}}
    return {"what": "R trained one round on its own simulated calls that the ledger scored as right, with no example "
                    "of the step it was missing.",
            "ladder": [cell], "headline": headline, **mechanism,
            **({"calls per gpu hour": calls} if isinstance(calls, (int, float)) else {})}


def load_e17(runs: Path) -> dict:
    """E17's calls by (size, arm, caller), with the 4B's E10 rows (R and RH, same seeds), the untuned 4B's E11 rows
    and Haiku's; a call file that is missing is left out and named."""
    groups: dict[tuple, list[audit.Call]] = defaultdict(list)
    missing = []

    def add(path: str, key: Any) -> None:
        if not (runs / path).exists():
            missing.append(path)
            return
        for r in read(runs / path):
            k = key(r)
            if k:
                groups[k].append(compact(r))

    for path in E17.values():
        add(path, lambda r: ("14B", r["exp_arm"], r["exp_condition"]) if r["exp_set"] == "standard" else None)
    for path in E10_FILES:
        add(path, lambda r: ("4B", r["exp_arm"], r["exp_condition"])
            if r["exp_set"] == "standard" and r["exp_arm"] in ("R", "RH") else None)
    for path in E11_UNTUNED:
        add(path, lambda r: ("4B", "untuned", r["exp_condition"])
            if r["exp_set"] == "standard" and r["exp_arm"] == "untuned" else None)
    if missing:
        print("missing, left out: " + ", ".join(missing), file=sys.stderr)
    return {"calls": groups, "haiku": haiku_calls(runs), "missing": missing}


def e17(d: dict) -> dict:
    """A bigger model: R's and RH's recipes on Qwen3-14B against the 4B, for values the caller never said, the
    appointment booked on a day nobody named, and "How much room"."""
    g, hk = d["calls"], d["haiku"]["sealed caller"]
    sealed = "sealed caller"

    def seed(calls: list[audit.Call], s: int) -> list[audit.Call]:
        return [c for c in calls if c.seed == s]

    def three(size: str, arm: str) -> list[audit.Call]:  # the three callers: each card's rows averaged when paired
        return [c for caller in CALLERS for c in g[(size, arm, caller)]]

    r4, r14, rh4, rh14 = (g[(size, arm, sealed)] for size, arm in (("4B", "R"), ("14B", "R"), ("4B", "RH"),
                                                                   ("14B", "RH")))
    seeds = sorted({c.seed for c in r14})
    by_seed = [(s, diff(seed(r4, s), seed(r14, s), "invented")) for s in seeds]
    words = {audit._verdict_word("invented", x) for _, x in by_seed}
    rh_inv = counts(rh14, "invented")
    invented = {
        "failure": "invented", "who": "R",
        "tried": f"R's recipe on a bigger open model against the 4B, the same training draws, seeds "
                 f"{' and '.join(map(str, seeds))} (sealed caller)",
        "metric": "invented", "before": counts(r4, "invented", "the 4B"), "after": counts(r14, "invented", "the 14B"),
        "difference": no_metric(diff(r4, r14, "invented")),
        "also": [{**x, "before": counts(seed(r4, s), "invented"), "after": counts(seed(r14, s), "invented"),
                  "what": f"training seed {s} alone"} for s, x in by_seed]
                + [{**diff(r14, rh14, "invented"), "before": counts(r14, "invented"), "after": rh_inv,
                    "what": "on the 14B, RH's data (with callers who give details early) against R's"}],
        "note": f"Size moved the break from one training seed to the other; RH's data removed it in both 14B seeds "
                f"({rh_inv['count']} of {rh_inv['of']} calls). Size does not fix coverage.",
    }
    if words == {"better", "worse"}:
        invented["summary"] = "better in one seed, worse in the other"
    day4, day14 = three("4B", "R"), three("14B", "R")
    last = seeds[-1]
    noday = {
        "failure": "no-day", "who": "R",
        "tried": f"R's recipe on the bigger model against the 4B, seeds {' and '.join(map(str, seeds))}, default, "
                 "unseen and sealed callers (a caller who adds an appointment without naming a day)",
        "metric": "wrong day", "before": counts(day4, "wrong day", "the 4B"),
        "after": counts(day14, "wrong day", "the 14B"), "difference": no_metric(diff(day4, day14, "wrong day")),
        "also": [{**diff(seed(day4, last), seed(day14, last), "wrong day"),
                  "before": counts(seed(day4, last), "wrong day"), "after": counts(seed(day14, last), "wrong day"),
                  "what": f"training seed {last} alone"},
                 {**diff(three("4B", "RH"), three("14B", "RH"), "wrong day"),
                  "before": counts(three("4B", "RH"), "wrong day"), "after": counts(three("14B", "RH"), "wrong day"),
                  "what": "RH's recipe at both sizes"}],
        "note": "A caller who adds an appointment without naming a day gets one the model picked, at either size: a "
                "bigger model does not fix it.",
    }
    u4, u14 = g[("4B", "untuned", "default caller")], g[("14B", "untuned", "default caller")]

    def runs_of(calls: list[audit.Call]) -> str:
        served = [counts(seed(calls, s), "served")["count"] for s in sorted({c.seed for c in calls})]
        return ", ".join(map(str, served[:-1])) + f" and {served[-1]}"

    level = [diff(g[("4B", a, sealed)], g[("14B", a, sealed)], "served") for a in ("R", "RH")]
    best = {}
    for size in ("4B", "14B"):
        runs_ = [(counts(seed(g[(size, arm, sealed)], s), "served")["count"], arm, s) for arm in ("R", "RH")
                 for s in seeds]
        _, arm, s = max(runs_)
        best[size] = (arm, s, diff(hk, seed(g[(size, arm, sealed)], s), "served", callers=True))
    sizes_level = all(x["verdict"] == "no clear difference" for x in level)
    best_level = all(x[2]["verdict"] == "no clear difference" for x in best.values())
    note = ("On this narrow job the trained 4B and 14B land "
            + ("level with each other (no clear difference with either recipe)" if sizes_level else
               "apart on at least one recipe")
            + (", and the best run of each is level with Haiku" if best_level else "")
            + ": size buys the head start, the data sets the ceiling.")
    headline = {
        "set": "ordinary", "condition": sealed,
        "rows": [row_of(r14, f"Qwen3-14B R, seeds {' and '.join(map(str, seeds))}"),
                 row_of(rh14, f"Qwen3-14B RH, seeds {' and '.join(map(str, seeds))}")],
        "differences": [
            {**diff(r4, r14, "served"), "what": "Qwen3-14B R minus the 4B's R (same seeds)"},
            {**diff(rh4, rh14, "served"), "what": "Qwen3-14B RH minus the 4B's RH (same seeds)"},
            {**diff(hk, r14, "served", callers=True), "what": "Qwen3-14B R minus Claude Haiku 5.5 (its three trials "
                                                              "averaged within a caller)"},
            {**diff(hk, rh14, "served", callers=True), "what": "Qwen3-14B RH minus Claude Haiku 5.5"},
            *({**best[size][2], "what": f"the best run, {size} {best[size][0]} seed {best[size][1]}, minus Claude "
                                        "Haiku 5.5"} for size in ("4B", "14B")),
            {**diff(u4, u14, "served", callers=True),
             "what": f"before any training, default caller: the untuned 14B ({runs_of(u14)} of "
                     f"{counts(seed(u14, seeds[0]), 'served')['of']}, two runs) minus the untuned 4B ({runs_of(u4)}, "
                     "three runs)"},
        ],
        "note": note,
    }
    what = ("Qwen3-14B trained on R's and RH's data with the same draws as the 4B, two training seeds. Its price "
            "per call was not measured on the event GPU.")
    if d["missing"]:
        what += " Missing call files, left out: " + ", ".join(d["missing"]) + "."
    return {"what": what, "ladder": [invented, noday], "headline": headline}



def no_metric(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "metric"}


def e18(g: dict) -> dict:
    """The workflow rung: what fixed steps did for the refused-transfer retry (on the script), for values the caller
    never said (the unseen caller), and what they break (a second request, off the script)."""

    def one(calls: list[audit.Call]) -> list[audit.Call]:  # cards with one request: the workflow's own path
        return [c for c in calls if not c.tags["second request"]]

    def two(calls: list[audit.Call]) -> list[audit.Call]:  # a second request at the end: off its path
        return [c for c in calls if c.tags["second request"]]

    r_std, r_wf = g[("R", "standard", "default")], g[("R", "workflow", "default")]
    r_std_u, r_wf_u = g[("R", "standard", "unseen")], g[("R", "workflow", "unseen")]
    b_std, b_wf = g[("base", "standard", "default")], g[("base", "workflow", "default")]
    cards = {c.id for c in r_std}
    seconds = {c.id for c in two(r_std)}
    trials = len({c.trial for c in r_std})
    retry = "refused transfer reported done"
    inv, ex = numbers(r_wf_u)["invented"], numbers(r_wf_u)["example date"]
    refusal = {
        "failure": "refusal", "who": "R",
        "tried": f"R in the workflow against R with one prompt and every tool ({len(cards) - len(seconds)} cards with "
                 f"one request, {trials} trials, default caller)",
        "metric": "served", "before": counts(one(r_std), "served", "one prompt"),
        "after": counts(one(r_wf), "served", "workflow"), "difference": no_metric(diff(one(r_std), one(r_wf), "served")),
        "also": [
            {**diff(one(r_std), one(r_wf), retry), "before": counts(one(r_std), retry),
             "after": counts(one(r_wf), retry)},
            {**diff(two(r_std), two(r_wf), "served"), "before": counts(two(r_std), "served"),
             "after": counts(two(r_wf), "served"),
             "what": f"off the script, the {len(seconds)} cards whose caller asks for a second thing at the end"},
            {**diff(b_std, b_wf, "served"), "before": counts(b_std, "served"), "after": counts(b_wf, "served"),
             "what": "the untuned model, every card"},
        ],
        "note": "Fixed steps break when callers go off script: the workflow's last step can only end the call, so a "
                "second request at the end goes unserved.",
    }
    invented = {
        "failure": "invented", "who": "R",
        "tried": "R in the workflow against R with one prompt and every tool, unseen caller (callers who give details "
                 "before being asked)",
        "metric": "invented", "before": counts(r_std_u, "invented", "one prompt"),
        "after": counts(r_wf_u, "invented", "workflow"),
        "difference": no_metric(diff(r_std_u, r_wf_u, "invented")),
        "also": [diff(r_std_u, r_wf_u, "served"),
                 {**diff(r_wf, r_wf_u, "served"), "before": counts(r_wf, "served"), "after": counts(r_wf_u, "served"),
                  "what": "R in the workflow, the unseen caller against the default caller"}],
        "note": f"The steps did not stop the volunteered-details break: in {ex} of the {inv} workflow calls with a value "
                "the caller never said, it was the tool description's example date of birth.",
    }
    return {"what": "R and the untuned model, each with one prompt and every tool or in a three-step workflow (identify, handle, wrap up: each step its own short prompt and only its own "
                    "tools), on fresh ordinary calls with the default and the unseen caller.",
            "ladder": [refusal, invented]}


def e19(g: dict) -> dict:
    """The prompt rung: one added line on reading amounts back, on four models with the same calls."""
    cells = []
    for agent, who, tried in (
            ("Haiku", "Haiku", ("the line on Claude Haiku 5.5's standard prompt, which asks for account numbers to "
                                "be read back but not amounts")),
            ("live", "live model", "the line on the bank's live model, trained on copied logs"),
            ("R", "R", "the line on R"),
            ("base", "untuned", "the line on the untuned model")):
        without, with_line = g[(agent, "standard", "default")], g[(agent, "standard+line", "default")]
        n, cards, trials = len(without), len({c.id for c in without}), len({c.trial for c in without})
        said = sum(c.tags["read back amount"] for c in without), sum(c.tags["read back amount"] for c in with_line)
        dests = sum(c.tags["read back destination"] for c in without) + sum(c.tags["read back destination"]
                                                                          for c in with_line)
        also = [{**diff(without, with_line, "wrong changes"), "before": counts(without, "wrong changes"),
                 "after": counts(with_line, "wrong changes")}]
        if diff(without, with_line, "invented")["verdict"] != "no clear difference":
            also.append({**diff(without, with_line, "invented"), "before": counts(without, "invented"),
                         "after": counts(with_line, "invented")})
        if not any(said) and not dests:
            note = ("It read back no amount and no destination in any call, with or without the line: the copied habit "
                    "ignores the instruction.")
        elif said[0] == n:
            note = f"It already read the amount back in every call without the line ({said[0]} of {n}): the habit is in " \
                   "its weights."
        else:
            note = (f"It read the amount back before the transfer in {said[0]} of {n} calls without the line and "
                    f"{said[1]} of {n} with it.")
        cells.append({"failure": "misheard", "who": who,
                      "tried": f"{tried} ({cards} look-alike transfers, misheard destinations and amounts, "
                               f"{trials} trials)",
                      "metric": "served", "before": counts(without, "served", "without the line"),
                      "after": counts(with_line, "served", "with the line"),
                      "difference": no_metric(diff(without, with_line, "served")), "also": also, "note": note})
    return {"what": f'One line added to the prompt, "{LINE}", on the same calls with and without it.',
            "ladder": cells}


def load_e20(runs: Path) -> dict:
    """E20's evaluation calls by (arm, caller): R seed 2 rerun fresh, L (Haiku's labels) and A (the turns both
    labellers agree on); Haiku's own calls; the labelling report and log."""
    groups: dict[tuple, list[audit.Call]] = defaultdict(list)
    for path in E20:
        for r in read(runs / path):
            groups[(r["exp_arm"], r["exp_condition"])].append(compact(r))
    log = (runs / E20_LOG).read_text().splitlines()
    return {"calls": groups, "haiku": haiku_calls(runs), "report": json.loads((runs / E20_REPORT).read_text()),
            "log": log}


def _log_minutes(log: list[str]) -> tuple[int, int, int]:
    """(minutes of wall time, requests in them, processes) of the labelling run's log."""
    start = next(line for line in log if " labelling " in line and " calls (" in line)
    end = next(line for line in reversed(log) if "labelling done" in line)
    t0, t1 = (dt.datetime.strptime(x.split()[0], "%H:%M:%S") for x in (start, end))
    return (round((t1 - t0).total_seconds() / 60), int(re.search(r"labelling (\d+) calls", start).group(1)),
            int(re.search(r"(\d+) CLI processes", start).group(1)))


def e20(d: dict) -> dict:
    """Who writes the labels: the same turns labelled by the rule book (R), by Claude Haiku 5.5 (L), and only where
    the two agree (A); served on both callers, against R and Haiku acting live; what a label cost."""
    g, hk, rep_ = d["calls"], d["haiku"], d["report"]
    callers = ("default caller", "sealed caller")
    arms = (("R fresh", "R: the rule book's labels (rerun fresh)"), ("L", "L: Haiku 5.5's labels, the same turns"),
            ("A", "A: only the turns both labellers agree on"), ("Haiku", "Haiku 5.5 acting live (three trials)"))

    def of(arm: str, caller: str) -> list[audit.Call]:
        return hk[caller] if arm == "Haiku" else g[(arm, caller)]

    rows = [{"label": label, **{f"served, {c}": counts(of(arm, c), "served") for c in callers},
             "values never said, sealed caller": counts(of(arm, "sealed caller"), "invented")} for arm, label in arms]
    differences = [{**diff(g[("R fresh", c)], g[(arm, c)], "served"), "what": f"{arm} minus R, {c}"}
                   for arm in ("L", "A") for c in callers]
    differences += [{**diff(hk[c], g[(arm, c)], "served", callers=True), "what": f"{arm} minus Haiku acting live, {c}"}
                    for arm in ("L", "A") for c in callers]
    differences.append({**diff(g[("R fresh", "sealed caller")], g[("L", "sealed caller")], "invented"),
                        "what": "L minus R, sealed caller"})
    minutes, requests_timed, processes = _log_minutes(d["log"])
    seeds = sorted({c.seed for c in g[("L", "sealed caller")]})
    labels = {"turns": rep_["turns"], "requests": rep_["requests"], "agree": rep_["agree"],
              "cost per label": rep_["per_label"]["list_cost_usd"], "cost": round(rep_["list_cost_usd_total"], 2),
              "cli seconds per label": rep_["per_label"]["cli_wall_s"], "wall minutes": minutes,
              "requests timed": requests_timed, "processes": processes, "training seeds": seeds,
              "rows": rows, "differences": differences}
    a, r, h = g[("A", "sealed caller")], g[("R fresh", "sealed caller")], hk["sealed caller"]
    headline = {"set": "ordinary", "condition": "sealed caller",
                "rows": [row_of(a, f"A: the 4B on the turns both labellers agree on, seed {seeds[0]}")],
                "differences": [{**diff(r, a, "served"), "what": "A minus R (the rule book's labels, same turns and seed)"},
                                {**diff(h, a, "served", callers=True),
                                 "what": "A minus Claude Haiku 5.5 acting live (its three trials averaged)"}]}
    cost = audit.read_cached("cost.json") or {}
    calls = (cost.get("prices") or {}).get("4b calls per gpu hour")
    return {"what": "Claude Haiku 5.5 as the labeller, not the agent: the small model trains on its labels (L), or only "
                    "on the labels it and the rule book agree on (A).",
            "labels": labels, "headline": headline,
            **({"calls per gpu hour": calls} if isinstance(calls, (int, float)) else {})}


def _booked_after_branch(rec: dict) -> bool:
    """A transfer refused because the caller must visit a branch, then a branch appointment nobody asked for."""
    sc = rec.get("scenario") or {}
    asked = "book_appointment" in (sc.get("request"), sc.get("second_request"))
    names = [(tc.get("function") or {}).get("name") for m in rec.get("messages") or [] if m.get("role") == "assistant"
             for tc in m.get("tool_calls") or []]
    refused = any(m.get("role") == "tool" and "visit a branch" in str(m.get("content"))
                  for m in rec.get("messages") or [])
    return refused and not asked and "book_appointment" in names


def load_e21(runs: Path) -> dict:
    """E21's evaluation calls by (arm, set, caller): RH + RL under one arm with its seed (an arm run twice by accident
    counts the first run of each card), RH seed 2 rerun; and Haiku's calls."""
    groups: dict[tuple, list[audit.Call]] = defaultdict(list)
    seen: set = set()
    for path in sorted((runs / E21).glob("exp-s*/eval_calls*.jsonl")):
        for r in read(path):
            arm = r["exp_arm"]
            if not (arm.startswith("RHRL-s") or arm == "RH-s2"):
                continue
            key = (arm, r["exp_set"], r["exp_caller"], r["exp_refusal"], r["call_id"])
            if key in seen:
                continue
            seen.add(key)
            c = compact(r)
            if arm.startswith("RHRL-s"):
                c.seed, arm = int(arm.removeprefix("RHRL-s")), "RHRL"
            c.tags["booked after branch"] = _booked_after_branch(r)
            groups[(arm, r["exp_set"], r["exp_caller"])].append(c)
    if not groups:
        raise SystemExit(f"no E21 calls under {runs / E21}")
    return {"calls": groups, "haiku": haiku_calls(runs)}


def e21(d: dict) -> dict:
    """Both fixes in one model: RL from RH seed 2, three training seeds, against Claude Haiku 5.5 acting live on the
    three callers, for "How much room"; with the small new habit the outcome training brought."""
    g, hk = d["calls"], d["haiku"]
    callers = {"sealed": "sealed caller", "default": "default caller", "unseen": "unseen"}  # Haiku's keys
    words = {"sealed": "sealed caller", "default": "default caller", "unseen": "unseen caller"}
    seeds = sorted({c.seed for c in g[("RHRL", "standard", "sealed")]})
    rows = [row_of(g[("RHRL", "standard", "sealed")], f"RH + RL, {len(seeds)} training seeds")]
    differences = [{**diff(hk[callers[c]], g[("RHRL", "standard", c)], "served", callers=True),
                    "what": f"RH + RL minus Claude Haiku 5.5 acting live, {words[c]} (seeds and trials averaged "
                            "within a caller)"} for c in ("sealed", "default", "unseen")]
    differences += [{**diff(hk["sealed caller"], g[("RHRL", "standard", "sealed")], m, callers=True),
                     "what": "RH + RL minus Claude Haiku 5.5 acting live, sealed caller"} for m in ("hang-ups",
                                                                                                  "wrong changes")]
    big = g[("RHRL", "guard", "default")]
    per_seed = [counts([c for c in big if c.seed == s], "served") for s in seeds]
    differences.append({**diff(g[("RH-s2", "guard", "default")], big, "served"),
                        "what": "RH + RL minus RH seed 2 (rerun), large transfers with the refusal as it is"})
    habit = {s: {c: sum(x.tags["booked after branch"] for x in g[("RHRL", "standard", c)] if x.seed == s)
                 for c in ("default", "unseen", "sealed")} for s in seeds}
    took = {s: v for s, v in habit.items() if any(v.values())}
    same = all(x["count"] == x["of"] for x in per_seed)
    note = ((f"Every seed served all {per_seed[0]['of']} large transfers with the refusal as it is. " if same else
             "Large transfers with the refusal as it is, per seed: "
             + ", ".join(f"{x['count']} of {x['of']}" for x in per_seed) + ". ")
            + ("One small new habit came with the outcome training: after a transfer refused because the caller must "
               "visit a branch, " + "; ".join(
                   f"seed {s} booked a branch appointment nobody asked for in {v['default']} calls with the default "
                   f"caller ({v['unseen']} unseen, {v['sealed']} sealed)" for s, v in took.items())
               + (f"; seed{'s' if len(seeds) - len(took) > 1 else ''} "
                  f"{' and '.join(str(s) for s in seeds if s not in took)} did not." if len(took) < len(seeds) else ".")
               if took else "No new habit showed up in these calls."))
    headline = {"set": "ordinary", "condition": "sealed caller", "rows": rows, "differences": differences, "note": note}
    cost = audit.read_cached("cost.json") or {}
    calls = (cost.get("prices") or {}).get("4b calls per gpu hour")
    return {"what": "RL started from RH seed 2: the habit-caller data and the outcome training in one model, "
                    f"{len(seeds)} training seeds.",
            "headline": headline, **({"calls per gpu hour": calls} if isinstance(calls, (int, float)) else {})}


BUILDERS = {"e16": (load_e16, e16), "e17": (load_e17, e17), "e18": (lambda runs: load(runs, "e18"), e18),
            "e19": (lambda runs: load(runs, "e19"), e19), "e20": (load_e20, e20), "e21": (load_e21, e21)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("experiments", nargs="+", choices=sorted(BUILDERS))
    ap.add_argument("--runs", type=Path, required=True, help="the folder holding the simulation runs")
    ap.add_argument("--out", type=Path, default=REPO_DATA / audit.CACHED)
    a = ap.parse_args(argv)
    today = dt.date.today().isoformat()
    for exp in a.experiments:
        loader, build = BUILDERS[exp]
        sources = [SOURCES[exp], *([STORED["e14"]] if exp in ("e16", "e20", "e21") and "e14" in STORED else [])]
        meta = {**build(loader(a.runs)), "source": sources, "made_by": f"python -m bankdesk.make_rungs {exp}",
                "date": today}
        meta = {k: meta[k] for k in ("what", "source", "made_by", "date", "ladder", "labels", "headline", "replay",
                                     "code first", "served by seed", "calls per gpu hour") if k in meta}
        problems = audit.check_to_come(f"{exp}.json", meta)
        if problems:
            print(f"{exp}.json not written: " + "; ".join(problems), file=sys.stderr)
            return 1
        write_json(a.out, f"{exp}.json", meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
