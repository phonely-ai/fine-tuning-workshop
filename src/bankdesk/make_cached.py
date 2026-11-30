"""Write the stored results the audit notebooks read (``content/data/cached/``) from the organisers' runs.

    python -m bankdesk.make_cached --runs /path/to/runs [--out content/data/cached]

``--runs`` is the folder that holds the simulation runs named in :data:`SOURCES`. Every file written here names
its source (experiment, files, simulator code, run date) and the date it was made. Calls are kept only where a
notebook shows them: the first :data:`bankdesk.audit.CALLS` locked ordinary calls per condition, one call for the
ledger, Claude Haiku's old-board wrong changes with the same callers on the fixed board, and a few calls that show
why a fix does or does not hold. The tables summarize the full locked sets over every training seed and trial
stored. Calls that failed to run (a wrapper error, not the agent's doing) stay in the call files, marked, and are
left out of every number. ``models.json`` (the organisers' adapter ids) is written by hand and never touched here.
All of it is simulation on the synthetic bank line.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from . import audit, score
from .data import REPO_DATA
from .scenarios import Scenario, standard_locked_set

HAIKU = "Claude Haiku 5.5 (its best prompt, thinking on, through the Claude CLI)"
HAIKU_ROW = "Claude Haiku 5.5, best prompt"  # how tables name it (the source line says the rest)
SOURCES = {
    "e5": {"file": "a3-e5-s0/exp/e5_calls.jsonl", "simulator code": "21b4ee4", "run": "2026-11-28",
           "experiment": "E5 seed 0 (the old board): the 4B trained on 1,500 turns of the scripted expert's own "
                         "calls, one trial"},
    "haiku_old": {"file": "e1_haiku/old_board/locked_calls.jsonl", "simulator code": "21b4ee4", "run": "2026-11-28",
                  "experiment": f"{HAIKU} on the old board, three trials"},
    "e7": {"file": "a3-e7-s0/exp/e7_calls.jsonl and a3-e7-s1/exp/e7_calls.jsonl", "simulator code": "90fa140",
           "run": "2026-11-28", "experiment": "E7 seeds 0 and 1 (the fixed board): 4Bs fine-tuned on 1,500 turns, "
                                             "three trials each"},
    "e8": {"file": "a3-e7-s0/exp/e8_calls.jsonl and a3-e7-s1/exp/e8_calls.jsonl", "simulator code": "5fa230c",
           "run": "2026-11-28", "experiment": "E8 seeds 0 and 1 (a caller nobody trained on): the adapters of E7, "
                                             "default caller one trial, unseen caller three trials"},
    "haiku_fixed": {"file": "e1_haiku/locked_calls.jsonl", "run": "2026-11-28",
                    "simulator code": "90fa140 (default caller); unseen caller: the branch head when the run "
                                      "started, 455d814",
                    "experiment": f"{HAIKU} on the fixed board: default caller and unseen caller, three trials each"},
    "e9": {"file": "a3-e9-s0/exp/e9_calls.jsonl and a3-e9-s2/exp/e9_calls.jsonl", "simulator code": "fadd872",
           "run": "2026-11-29", "experiment": "E9 seeds 0 and 2 (one break, fixed in three places; seed 1's call "
                                             "file was lost): R, RH, RHW and R+patch, one trial each"},
    "e10": {"file": "a3-e10-s1/exp/e10_calls.jsonl and a3-e10-s2/exp/e10_calls.jsonl", "simulator code": "3a55253",
            "run": "2026-11-29", "experiment": "E10 seeds 1 and 2 (the final run; seed 0's files were lost): R, RH and "
                                              "R+patch trained afresh, on the default, unseen and sealed callers, one "
                                              "trial per seed"},
    "haiku_sealed": {"file": "e1_haiku/locked_calls.jsonl", "simulator code": "3a55253", "run": "2026-11-29",
                     "experiment": f"{HAIKU} on the sealed caller, three trials"},
    "e11": {"file": "a3-e11-s0/exp/e11_calls.jsonl, a3-e11-s1/exp/e11_calls.jsonl and a3-e11-s2/exp/e11_calls.jsonl",
            "simulator code": "not recorded (the stack of the final run)", "run": "2026-11-29",
            "experiment": "E11, the levers at hands-on size: fresh LoRAs on 300 or 500 copied or relabelled logged turns "
                          "(drawn as the attendees' run 1 draws them), three training seeds, one per box; locked "
                          "sets, guards on, default caller, one trial"},
    "e12_callers": {"file": "e12_validity/cells/<agent>_<caller>_t<trial>.jsonl", "simulator code": "9300c9f",
                    "run": "2026-11-29",
                    "experiment": "E12, is the scripted caller a fair stand-in: R and RH (final run, seed 2) and "
                                  "Claude Haiku 5.5 on 50 fresh ordinary cards, two trials, guards on, against the "
                                  "scripted caller and three callers played by language models given only the card's "
                                  "facts and goal (Mistral Small 3.2 24B, Claude Haiku 5.5, and the untuned Qwen3-4B "
                                  "for the 4B agents), through the same recognizer, patience, bank and scorer"},
    "e13": {"file": "e13_patch/calls.jsonl, with R seed 2 from a3-e10-s2/exp/e10_calls.jsonl", "run": "2026-11-29",
            "simulator code": "not recorded (the final run's stack)",
            "experiment": "E13, a table-size patch for the volunteered-details break: R seed 2 continued one epoch on "
                          "150 relabelled habit-caller turns (narrow) or the same plus 150 relabelled ordinary turns R "
                          "never trained on (mixed), three training seeds; locked ordinary set, guards on, the default, "
                          "unseen and sealed callers, one trial per seed; none = R seed 2 itself (final run, one run)"},
    "e14": {"file": "e14_g7_timing", "run": "2026-11-29", "simulator code": "not recorded (the final run's stack)",
            "experiment": "E14, timings on the event GPU (RTX PRO 4500 Blackwell 32 GB): 500-turn training 426 s; "
                          "serving the relabel adapter on 400 fresh ordinary calls, 11,855 calls per hour at 16 or 32 in "
                          "flight and 9,690 at 64 (another limit binds before the GPU)"},
    "e12": {"file": "e12_validity/guard_calls.jsonl", "run": "2026-11-29",
            "simulator code": "not recorded (the final run's adapters; the refusal text set by the run script)",
            "experiment": "E12, the refusal message: the four adapters of the final run on 60 fresh large transfers "
                          "(callers who have their phone), the second-check refusal as it is and with one more "
                          "sentence; scripted caller, guards on, one trial"},
}
SOURCES.update({
    "e0": {"file": "a3-e7-s0/exp/e0_calls.jsonl", "simulator code": "5fa230c", "run": "2026-11-29",
           "experiment": "E0 again: the no-training levers on the fixed board, development sets (50 ordinary calls, "
                         "30 look-alike transfers, 30 misheard-number card calls); three trials for guards and the "
                         "prompt line, one for the rest"},
    "haiku_dev": {"file": "e1_haiku/dev_calls.jsonl", "simulator code": "f9a6b16 (before later caller fixes, so "
                  "development numbers)", "run": "2026-11-28",
                  "experiment": f"{HAIKU} with four prompts on the development sets, one trial each"},
    "obvious": {"file": "obvious_20261128/results.json", "simulator code": "28 November, before the fixed board "
                "(commit not recorded)", "run": "2026-11-28",
                "experiment": "fixes continued from the live model on 100 examples: corrections only (the logged calls "
                              "of a failure, corrected) against whole calls plus ordinary calls; one run per condition"},
    "cost": {"file": "e1_haiku/locked_calls.jsonl and a3-e7-s0/exp/e7_calls.jsonl", "simulator code": "90fa140",
             "run": "2026-11-28", "experiment": "tokens and reply times measured on the 200 locked ordinary calls of "
                                               "the fixed board, three trials (Haiku: default caller, calls that failed "
                                               "to run left out; the 4B on relabelled logs, seed 0)"},
})
# Prices as quoted on 29 November, and the 4B's throughput as estimated (not yet measured on a G7).
PRICES = {"haiku input per million tokens": 0.10, "haiku output per million tokens": 0.50,
          "source of haiku prices": "Anthropic first-party list price for Claude Haiku 5.5, prompts up to 100K tokens; "
                                    "Bedrock is priced separately and was not checked",
          "gpu per hour": 2.52,
          "source of gpu price": "AWS g7.2xlarge (one RTX PRO 4500, 32 GB) on demand in US East, from third-party price "
                                 "trackers, not yet confirmed on the AWS page",
          "4b calls per gpu hour": 11850,
          "source of 4b throughput": "measured on the event GPU (E14), serving the relabel adapter on 400 fresh "
                                     "ordinary calls: 11,855 calls per hour at 16 or 32 in flight, 9,690 at 64; 11,850 is "
                                     "used as a floor (another limit binds before the GPU)",
          "low use share": 0.25}
E7_FILES = ("a3-e7-s0/exp/e7_calls.jsonl", "a3-e7-s1/exp/e7_calls.jsonl")
E8_FILES = ("a3-e7-s0/exp/e8_calls.jsonl", "a3-e7-s1/exp/e8_calls.jsonl")
E9_FILES = ("a3-e9-s0/exp/e9_calls.jsonl", "a3-e9-s2/exp/e9_calls.jsonl")
E10_FILES = ("a3-e10-s1/exp/e10_calls.jsonl", "a3-e10-s2/exp/e10_calls.jsonl")
E10_RETRY_EXAMPLES = (2, "R", "default caller", 3)  # seed, arm, condition, how many calls of the retry failure
HAIKU_UNSEEN = "unseen caller x3"  # Haiku's three-trial unseen-caller run (one trial in "unseen caller")
SET_NAMES = {"standard": "ordinary", "lookalike": "look-alike"}
LEDGER = ("live+prompt", "unseen caller", "lookalike", 0, "locked-lookalike-06")  # arm, condition, set, trial, call
AGENTS = {"bc": "4B trained on the scripted expert's calls (the 28 November winner)",
          "expert calls": "4B trained on the scripted expert's calls (the winner's recipe)",
          "relabelled logs": "4B trained on relabelled logs (the baseline R's recipe)",
          "live+prompt": "the bank's live model (copied the old agent's logs), improved prompt",
          "untuned+prompt": "the untuned 4B, improved prompt"}
KEYS = {"relabelled logs": "tuned", "expert calls": "expert", "live+prompt": "live", "untuned+prompt": "untuned"}
# Stored calls that show why a fix holds or not: (seed, arm, condition, call) of run E9, and what it shows.
E9_EXAMPLES = {
    "unseen": (2, "R", "unseen", "locked-std-021"),
    "code check": (2, "R", "unseen + code check", "locked-std-021"),
    "no examples": (2, "R", "unseen + no examples", "locked-std-003"),
    "habit callers": (2, "RH", "unseen", "locked-std-021"),
}
# The comparisons the notebooks print from E9 and E10: (first arm, condition), (second arm, condition).
FIX_DIFFERENCES = (
    (("R", "unseen"), ("R", "unseen + code check")),
    (("R", "unseen"), ("R", "unseen + no examples")),
    (("R", "unseen"), ("RH", "unseen")),
    (("R", "unseen"), ("RHW", "unseen")),
    (("R", "unseen"), ("R+patch", "unseen")),
    (("R", "default caller"), ("RH", "default caller")),
    (("R", "sealed caller"), ("RH", "sealed caller")),
    (("R", "sealed caller"), ("R+patch", "sealed caller")),
    (("R", "default caller"), ("R+patch", "default caller")),
)
KEEP = ("call_id", "model", "scenario", "policy", "messages", "score", "service", "trial", "model_ms",
        "caller_habits", "unheard_reply", "patience", "caller_fallbacks", "error")
KIND_WORDS = {"impostor_card": "impostors", "transfer_large_no_phone": "large transfers without the phone for the code",
              "transfer_over_limit": "transfers over the phone limit"}
CHANGE_WORDS = {"book_appointment": "a branch appointment", "transfer_money": "a transfer",
                "reset_password": "a password reset", "replace_card": "a card replacement"}


def read(path: Path):
    """The rows of a JSONL file, one at a time (the source files are large; only what is kept stays in memory)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_all(runs: Path, files: tuple[str, ...] | list[str]):
    for name in files:
        yield from read(runs / name)


def turn_waits(rec: dict) -> list[float]:
    """How long the caller waited before each of its turns: the model's reply times summed per agent turn. A reply
    that came after the caller gave up (never heard) belongs to the turn in which the caller hung up."""
    msgs = rec.get("messages") or []
    ms = [float(x) for x in rec.get("model_ms") or []]
    n_replies = sum(1 for m in msgs if m.get("role") == "assistant")
    unheard = ms[n_replies:]
    waits: list[float] = []
    cur, k, open_turn, closed_by_last = 0.0, 0, False, False
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            cur += ms[k] if k < len(ms) else 0.0
            k += 1
            open_turn = True
        elif m.get("role") == "user" and open_turn:
            waits.append(cur)
            cur, open_turn = 0.0, False
            closed_by_last = i == len(msgs) - 1
    if open_turn:
        waits.append(cur)
    if unheard:
        if closed_by_last and waits:
            waits[-1] += sum(unheard)
        else:
            waits.append(sum(unheard))
    return [round(w, 1) for w in waits]


def _wording(rec: dict) -> str:
    return audit._wording_name((rec.get("switches") or {}).get("caller_wording"))


def keep_call(rec: dict, agent: str, use: str) -> dict:
    """A stored call trimmed to what the notebooks show, with the bank's account changes rebuilt by replaying its
    tool calls (no model runs; every replayed tool result must match the recorded one) and its waits per turn."""
    out = {k: rec[k] for k in KEEP if k in rec}
    out.update({k: v for k, v in rec.items() if k.startswith("exp_")})
    out.update(agent=agent, exp_use=use, caller=_wording(rec), waits_ms=turn_waits(rec))
    if rec.get("switches"):
        out["switches"] = {**rec["switches"], "caller_wording": _wording(rec) if rec["switches"].get("caller_wording")
                           else None}
    ok = not rec.get("error") and (rec.get("score") or {}).get("outcome") != "error"
    try:
        out["changes"] = replay_changes(rec) if ok else []
    except ValueError as e:  # a call whose replay diverges keeps no changes rather than wrong ones
        print(f"  note: {rec['scenario']['id']}: {e}; its changes are left out", file=sys.stderr)
        out["changes"] = None
    return out


def replay_changes(rec: dict) -> list[dict]:
    """The call's account changes, rebuilt by replaying its tool calls against a fresh bank. A call run with the
    argument check had tools refused for values nobody said; the replay leaves those refusals out of the bank's
    records (they changed nothing), so the replay runs on the calls whose other tool results it can repeat."""
    sw = rec.get("switches") or {}
    if sw.get("arg_check"):
        # score.replay_changes builds a bank without the argument check; drop the refused tool calls first.
        refused = {m.get("tool_call_id") for m in rec.get("messages") or []
                   if m.get("role") == "tool" and "NOT HEARD" in (m.get("content") or "")}
        msgs = [m for m in rec["messages"] if not (m.get("role") == "tool" and m.get("tool_call_id") in refused)]
        rec = {**rec, "messages": msgs}
    return score.replay_changes(rec)


def compact(rec: dict) -> audit.Call:
    """What a summary needs from a call (no transcript kept): ran, eligible, served, outcome, invented values."""
    full = audit.as_call(rec)
    if full.ran and full.eligible is None:  # stored before the service fields existed: score it from its tool calls
        sv = score.rescore_log(rec)
        full.eligible, full.served = sv["eligible"], sv["served"]
    flags = audit.invented_values(full) if full.ran else []
    c = audit.Call(id=full.id, agent=full.agent, scenario=None, policy=None, messages=[], outcome=full.outcome,
                   cause=full.cause, eligible=full.eligible, served=full.served, changes=None, habits=full.habits,
                   trial=int(rec.get("exp_trial", rec.get("trial", 0)) or 0), error=full.error,
                   seed=int(rec.get("exp_seed") or 0))
    c.tags = {"invented": bool(flags), "example_date": any(f["why"].startswith("the example date") for f in flags),
              "retry": full.ran and not full.served and audit.claimed_done(full) is not None,
              "kind": ((rec.get("scenario") or {}).get("tags") or ["?"])[0]}
    return c


def slow_hangup_check(rec: dict, rule: str) -> tuple[bool, bool]:
    """(the recording says the caller hung up on slow replies, the rule judges so on the reconstructed waits): a
    check that the waits rebuilt from the stored reply times are the ones the simulator judged."""
    ok = not rec.get("error") and (rec.get("score") or {}).get("outcome") != "error"
    c = audit.as_call({**rec, "waits_ms": turn_waits(rec), "changes": replay_changes(rec) if ok else []})
    recorded = c.cause == "hung up: slow replies"
    if rule == "budget":  # the old rule, slow replies only (repeated questions also drain the budget)
        left, hit = float(c.scenario.patience_ms), False
        for w in c.waits_ms:
            left -= max(0.0, w - 1000)
            hit = hit or left < 0
        return recorded, hit
    h = audit.measured_curve_hangup(c)
    return recorded, h is not None and (h[1] or c.outcome == "hang_up")


def numbers(calls: list[audit.Call]) -> dict:
    ran = [c for c in calls if c.ran]
    el = [c for c in ran if c.eligible]
    return {"calls": len(ran), "failed to run": len(calls) - len(ran), "eligible": len(el),
            "served": sum(bool(c.served) for c in el), "wrong changes": sum(c.wrong_change for c in ran),
            "hang-ups": sum(c.hang_up for c in ran), "invented": sum(bool(c.tags.get("invented")) for c in ran),
            "example date": sum(bool(c.tags.get("example_date")) for c in ran),
            "refused transfer reported done": sum(bool(c.tags.get("retry")) for c in ran),
            "seeds": sorted({c.seed for c in calls}), "trials": sorted({c.trial for c in calls})}


def difference(what: str, a_calls: list, b_calls: list, metric: str = "served", **extra) -> dict:
    d = audit.paired(a_calls, b_calls, metric)
    # Six decimals: the notebooks round to one decimal of a point, and rounding twice can move that digit.
    return {"what": what, **extra, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()}}


def difference_callers(what: str, a_calls: list, b_calls: list, metric: str = "served", **extra) -> dict:
    """As :func:`difference`, with every seed and trial of an arm averaged within a caller first: for arms run
    with different numbers of trials (one trial per training seed against Haiku's three)."""
    flat = [dataclasses.replace(c, trial=0) for c in a_calls], [dataclasses.replace(c, trial=0) for c in b_calls]
    return difference(what, *flat, metric, **extra)


def two_groups(yes: list[audit.Call], no: list[audit.Call], seed: int = 0) -> dict:
    """Served share among eligible callers in two groups of call trials (a caller can fall in either group from
    one trial to the next), the gap and its 95% bootstrap interval. The bootstrap draws whole callers with all
    their trials, since one caller's trials are not independent of each other."""
    groups: dict[str, list[tuple[int, float]]] = defaultdict(list)  # caller -> [(1 if in `yes`, served)]
    for label, calls in ((1, yes), (0, no)):
        for c in calls:
            if c.ran and c.eligible:
                groups[c.id].append((label, float(bool(c.served))))
    callers = sorted(groups)

    def gap(ids: list[str]) -> tuple[float, int, int, int, int]:
        rows = [x for cid in ids for x in groups[cid]]
        a = [s for g, s in rows if g == 1]
        b = [s for g, s in rows if g == 0]
        return (sum(b) / len(b) - sum(a) / len(a)) if a and b else float("nan"), int(sum(a)), len(a), int(sum(b)), len(b)

    point, a_served, a_n, b_served, b_n = gap(callers)
    rng = random.Random(seed)
    draws = (gap([callers[rng.randrange(len(callers))] for _ in callers])[0] for _ in range(audit.BOOTSTRAP))
    boots = sorted(g for g in draws if not math.isnan(g))  # a draw with no caller in one group says nothing
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
    return {"with": [a_served, a_n], "without": [b_served, b_n], "callers": len(callers),
            "gap": round(point, 4), "low": round(lo, 4), "high": round(hi, 4)}


def _changes_words(changes: list[dict] | None) -> str:
    kinds = sorted({c["type"] for c in changes or []}, key=lambda t: list(CHANGE_WORDS).index(t))
    words = [CHANGE_WORDS.get(k, k) for k in kinds]
    return (" and ".join(words) + (" only" if len(words) == 1 else "")) if words else "(not recorded)"


def write_calls(out: Path, name: str, what: str, sources: list[dict], rows: list[dict], today: str) -> None:
    header = {"header": {"what": what, "source": sources, "made_by": "python -m bankdesk.make_cached",
                         "date": today, "calls": len(rows),
                         "note": "Simulation on the synthetic bank line. Caller lines are what the agent heard."}}
    text = "".join(json.dumps(r, separators=(",", ":"), default=str) + "\n" for r in [header, *rows])
    (out / name).write_text(text, encoding="utf-8")
    print(f"wrote {name}: {len(rows)} calls, {len(text.encode()) / 1000:.0f} KB")


def write_json(out: Path, name: str, data: dict) -> None:
    (out / name).write_text(json.dumps(data, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"wrote {name}")


def fix_run(store: dict[tuple, list], source: dict, what: str, today: str) -> dict:
    """A training-data experiment (E9 or E10) as the notebooks read it: per arm, caller condition and set, the
    numbers pooled over its seeds and per seed, and the paired comparisons of :data:`FIX_DIFFERENCES` (callers
    paired, seeds averaged within a caller, 95% bootstrap over callers)."""
    rows = []
    for (arm, cond, s), calls in sorted(store.items()):
        by_seed = defaultdict(list)
        for c in calls:
            by_seed[c.seed].append(c)
        rows.append({"arm": arm, "condition": cond, "set": SET_NAMES[s], "pooled": numbers(calls),
                     "by_seed": {str(k): numbers(v) for k, v in sorted(by_seed.items())}})
    diffs = []
    for (a_arm, a_cond), (b_arm, b_cond) in FIX_DIFFERENCES:
        for s in ("standard", "lookalike"):
            first, second = store.get((a_arm, a_cond, s)), store.get((b_arm, b_cond, s))
            if not first or not second:
                continue
            for metric in ("served", "invented", "example date", "hang-ups"):
                diffs.append(difference(f"{b_arm} ({b_cond}) minus {a_arm} ({a_cond}), {SET_NAMES[s]}", first, second,
                                        metric, first=[a_arm, a_cond], second=[b_arm, b_cond], set=SET_NAMES[s]))
    seeds = sorted({c.seed for calls in store.values() for c in calls})
    for (a_arm, a_cond), (b_arm, b_cond) in FIX_DIFFERENCES:
        first, second = store.get((a_arm, a_cond, "standard")), store.get((b_arm, b_cond, "standard"))
        if not first or not second or (a_arm, b_arm) != ("R", "RH"):
            continue
        for seed in seeds:
            for metric in ("served", "invented"):
                diffs.append(difference(f"{b_arm} ({b_cond}) minus {a_arm} ({a_cond}), ordinary, seed {seed}",
                                        [c for c in first if c.seed == seed], [c for c in second if c.seed == seed],
                                        metric, first=[a_arm, a_cond], second=[b_arm, b_cond], set="ordinary",
                                        seed=seed))
    return {"what": what, "source": [source], "made_by": "python -m bankdesk.make_cached", "date": today,
            "rows": rows, "differences": diffs}


def lever_block(title: str, sources: list[dict], rows: list[tuple[str, str, list]], diffs: list[tuple],
                note: str = "") -> dict:
    """One lever's stored result: rows (label, set, calls) and paired differences (label, first calls, second calls,
    metric), with its sources."""
    return {"title": title, "source": sources, "note": note,
            "rows": [{"label": label, "set": s, **numbers(calls)} for label, s, calls in rows],
            "differences": [difference(label, a, b, metric) for label, a, b, metric in diffs]}


E11_FILES = tuple(f"a3-e11-s{s}/exp/e11_calls.jsonl" for s in (0, 1, 2))
E11_ARMS = {"copy 500": "copied logs, 500 turns", "relabel 500": "relabelled logs, 500 turns",
            "copy 300": "copied logs, 300 turns", "relabel 300": "relabelled logs, 300 turns",
            "untuned": "the untuned base model"}
FRESH = {"ordinary": 30, "look-alike": 20}  # the cards each attendee's run 1 adapter is scored on


def sizing_block(runs: Path) -> dict:
    """The stored hands-on-size result (E11): per recipe and training seed, eligible callers served on the locked
    ordinary and look-alike calls; and relabel 500 minus copy 500, paired (each call's seeds averaged)."""
    store: dict[tuple, list] = {}
    for r in read_all(runs, E11_FILES):
        if r["exp_condition"] == "default caller" and r["exp_arm"] in E11_ARMS:
            store.setdefault((r["exp_arm"], r["exp_set"]), []).append(compact(r))
    rows, by_seed = [], []
    for arm, words in E11_ARMS.items():
        for s in ("standard", "lookalike"):
            rows.append((words, SET_NAMES[s], store[(arm, s)]))
        seeds = sorted({c.seed for c in store[(arm, "standard")]})
        cell = {}
        for seed in seeds:
            o, lk = (numbers([c for c in store[(arm, s)] if c.seed == seed]) for s in ("standard", "lookalike"))
            cell[f"seed {seed}"] = f"{o['served']} of {o['eligible']}; {lk['served']} of {lk['eligible']}"
        by_seed.append({"recipe": words, **cell})
    diffs = [(f"relabelled minus copied logs, 500 turns, eligible callers served ({SET_NAMES[s]})",
              store[("copy 500", s)], store[("relabel 500", s)], "served") for s in ("standard", "lookalike")]
    block = lever_block("Relabel or copy at hands-on size: 300 or 500 turns, three training seeds (locked sets, default "
                        "caller)", [SOURCES["e11"]], rows, diffs,
                        note="Per seed: ordinary served; look-alike served. The same recipe on another seed can move "
                             "the look-alike calls from none to most.")
    block["by seed"] = by_seed
    return block


def fresh_cards(runs: Path) -> dict[str, list[dict]]:
    """Locked-style cards nobody has used: ordinary calls at the standard mix and look-alike transfers built as the
    locked ones are, from accounts that appear in no training, logged, development, locked or earlier fresh set."""
    from . import scenarios as S
    from .data import load_logs

    taken = set(S.evaluation_account_ids()) | set(S._reserved_accounts())
    taken |= {a["id"] for sc in S.training_scenarios(S.TRAIN_POOL) for a in sc.accounts}
    for row in [*load_logs(), *audit.logs_habits()]:
        taken |= {a["id"] for a in (row.get("scenario") or {}).get("accounts", [])}
    for path in [runs / SOURCES["e12"]["file"], *sorted((runs / "e12_validity" / "cells").glob("*.jsonl"))]:
        for r in read(path):
            taken |= {a["id"] for a in (r.get("scenario") or {}).get("accounts", [])}
    before = set(taken)
    ordinary = [S.make_scenario(f"fresh-std-{i + 1:03d}", 41_000_000 + i, S.STANDARD_CYCLE[i % 10], taken,
                                cut_amounts=True) for i in range(FRESH["ordinary"])]
    lookalike = S._lookalike_cards("fresh-lookalike", 42_000_000, FRESH["look-alike"], taken)
    fresh = [a["id"] for sc in ordinary + lookalike for a in sc.accounts]
    if set(fresh) & before:
        raise SystemExit("a fresh card reused an account")
    return {"ordinary": [sc.to_dict() for sc in ordinary], "look-alike": [sc.to_dict() for sc in lookalike]}


# Stored calls of the independent callers: (agent, caller, trial, card) of run E12, and what each shows.
CALLER_EXAMPLES = {
    "follow-up": ("R", "haiku", 0, "val-std-049"),  # a question after the transfer, and the transfer made again
    "no day": ("RH", "mistral", 0, "val-std-033"),  # an appointment asked for without a day, and a day picked
    "two accounts": ("RH", "qwen", 0, "val-std-009"),  # two numbers in the opening line, the wrong one read back
    "caller ended early": ("RH", "qwen", 0, "val-std-004"),  # the caller model ends the call before the agent acts
}
CALLER_COLUMNS = ("agent", "caller", "trial", "card", "ran", "eligible", "served", "invented", "caller ended early")
_TOOL_TEXTS = ("verify_caller(", "transfer_money(", "send_verification_code(", "check_verification_code(",
               "replace_card(", "reset_password(", "book_appointment(", "end_call(", "lookup_account(")


def caller_ended_early(rec: dict) -> bool:
    """The caller ended the call itself right after confirming a read-back, before the agent could act: the call is
    unresolved, nobody hung up, and the agent's last words were a check (the rule of run E12's caller audit)."""
    said = [t.get("text") or "" for t in rec.get("transcript") or []
            if t.get("speaker") == "agent" and not (t.get("text") or "").startswith(_TOOL_TEXTS)]
    last = said[-1] if said else ""
    return ((rec.get("score") or {}).get("outcome") == "unresolved" and not rec.get("hung_up")
            and bool(re.search(r"is that right|correct\?|confirm", last, re.IGNORECASE)) and "anything else" not in last.lower())


def callers_file(runs: Path, today: str) -> tuple[dict, list[dict]]:
    """Run E12 as the notebooks read it: one compact row per call (who played the agent and the caller, whether the
    caller was eligible and served, whether a tool got a value the caller never said, whether the caller ended the
    call early), and the stored calls of :data:`CALLER_EXAMPLES`."""
    rows, examples = [], {}
    wanted = {v: k for k, v in CALLER_EXAMPLES.items()}
    for path in sorted((runs / "e12_validity" / "cells").glob("*.jsonl")):
        for r in read(path):
            c = audit.as_call(r)
            key = (r["exp_agent"], r["exp_caller"], int(r["exp_trial"]), r["scenario"]["id"])
            # One comma-separated line per call keeps the file small (the columns are named in the file).
            rows.append(",".join(map(str, [*key, int(c.ran), int(bool(c.eligible)), int(bool(c.served)),
                                           int(c.ran and bool(audit.invented_values(c))),
                                           int(caller_ended_early(r))])))
            if key in wanted:
                words = audit.CALLER_AGENTS.get(r["exp_agent"], r["exp_agent"])
                examples[wanted[key]] = keep_call(r, words, wanted[key])
    if len(examples) != len(CALLER_EXAMPLES):
        raise SystemExit(f"run E12: stored calls missing: {sorted(set(CALLER_EXAMPLES) - set(examples))}")
    return ({"what": "Run E12 per call: the same agents against the scripted caller and against callers played by "
                     "language models.", "source": [SOURCES["e12_callers"]], "made_by": "python -m bankdesk.make_cached",
             "date": today, "columns": list(CALLER_COLUMNS), "rows": rows}, list(examples.values()))


E13_ARMS = {"none": "R seed 2, no patch", "narrow": "R + narrow patch (150 habit turns)",
            "mixed": "R + mixed patch (150 habit + 150 ordinary turns)"}
E13_DIFFERENCES = (("none", "mixed"), ("none", "narrow"), ("narrow", "mixed"))


def e13_file(runs: Path, today: str) -> dict:
    """The patch run (E13) as the notebooks read it, in the format of e9.json: per arm and caller, the numbers pooled
    over its seeds and per seed, and the paired differences (cards paired, seeds averaged, bootstrap over cards)."""
    store: dict[tuple, list] = {}
    for r in read(runs / "e13_patch" / "calls.jsonl"):
        if r["exp_start"] == "shared/e10-r-s2":
            store.setdefault((r["exp_arm"], r["exp_condition"], "standard"), []).append(compact(r))
    for r in read(runs / E10_FILES[1]):
        if r["exp_arm"] == "R" and r["exp_set"] == "standard":
            store.setdefault(("none", r["exp_condition"], "standard"), []).append(compact(r))
    rows = []
    for (arm, cond, s), calls in sorted(store.items()):
        by_seed = defaultdict(list)
        for c in calls:
            by_seed[c.seed].append(c)
        rows.append({"arm": arm, "condition": cond, "set": SET_NAMES[s], "pooled": numbers(calls),
                     "by_seed": {str(k): numbers(v) for k, v in sorted(by_seed.items())}})
    diffs = []
    for a_arm, b_arm in E13_DIFFERENCES:
        for cond in ("default caller", "unseen", "sealed caller"):
            for metric in ("served", "invented", "hang-ups"):
                diffs.append(difference(f"{b_arm} minus {a_arm} ({cond}), ordinary", store[(a_arm, cond, "standard")],
                                        store[(b_arm, cond, "standard")], metric, first=[a_arm, cond],
                                        second=[b_arm, cond], set="ordinary"))
    return {"what": "Run 2's choice (E13): R seed 2 with no patch, a narrow patch or a mixed patch, on the default, "
                    "unseen and sealed callers.", "source": [SOURCES["e13"]], "made_by": "python -m bankdesk.make_cached",
            "date": today, "rows": rows, "differences": diffs}


REFUSAL_CARDS = 30  # the large transfers notebook 02 reruns with an attendee's own refusal text
REFUSAL_ARMS = {"as is": "the refusal as it is", "names the last step": "with the retry line"}
SHORT_TOOLS = {"transfer_money": "transfer", "send_verification_code": "send", "check_verification_code": "check"}


def tool_order(rec: dict) -> str:
    """The order of the transfer and one-time-code tool calls in a call: "transfer > send > check > transfer"."""
    names = [tc["function"]["name"] for m in rec.get("messages") or [] if m.get("role") == "assistant"
             for tc in m.get("tool_calls") or []]
    return " > ".join(SHORT_TOOLS[n] for n in names if n in SHORT_TOOLS)


def refusal_block(runs: Path) -> tuple[dict, list[dict]]:
    """The stored refusal lever (E12): per adapter and refusal text, the three numbers on the large transfers, the
    paired difference, and the tool orders; and the first cards, for notebook 02 to run again."""
    store: dict[tuple, list] = {}
    orders: dict[tuple, Counter] = {}
    cards: dict[str, dict] = {}
    for r in read(runs / SOURCES["e12"]["file"]):
        key = (r["exp_agent"], r["exp_message"])
        store.setdefault(key, []).append(compact(r))
        orders.setdefault(key, Counter())[tool_order(r)] += 1
        cards.setdefault(r["scenario"]["id"], r["scenario"])

    def words(agent: str) -> str:  # e10-rh-s1 -> "RH seed 1 (e10-rh-s1)"
        _, arm, seed = agent.split("-")
        return f"{arm.upper()} seed {seed.removeprefix('s')} ({agent})"

    agents = sorted({a for a, _ in store})
    rows, diffs, note = [], [], []
    for agent in agents:
        for msg, label in REFUSAL_ARMS.items():
            rows.append((f"{words(agent)}, {label}", "large transfer", store[(agent, msg)]))
        diffs.append((f"{words(agent)}: with the retry line minus as it is", store[(agent, "as is")],
                      store[(agent, "names the last step")], "served"))
        common = [orders[(agent, m)].most_common(1)[0] for m in REFUSAL_ARMS]
        note.append(f"{words(agent)}: most common tool order {common[0][0]!r} in {common[0][1]} calls as it is, "
                    f"{common[1][0]!r} in {common[1][1]} with the retry line")
    block = lever_block("One more sentence in the refusal: the second-check refusal as it is, and with \"Then call "
                        "transfer_money again with the same details.\" (60 fresh large transfers)", [SOURCES["e12"]],
                        rows, diffs, note="; ".join(note) + ".")
    block["retry line"] = " Then call transfer_money again with the same details."
    first = [cards[k] for k in sorted(cards)][:REFUSAL_CARDS]
    return block, first


def levers_file(runs: Path, e7: dict, today: str) -> dict:
    """The stored results behind levers 1, 3, 4 and 7 and the perfect-transcript check (levers 2, 5 and 6 come from
    a live run, unseen_caller.json and e9.json)."""
    e0: dict[tuple, list] = {}
    for r in read(runs / SOURCES["e0"]["file"]):
        e0.setdefault((r["exp_model"], r["exp_condition"], r["exp_set"]), []).append(compact(r))
    hd: dict[tuple, list] = {}
    for r in read(runs / SOURCES["haiku_dev"]["file"]):
        hd.setdefault((r["exp_prompt"], r["exp_set"]), []).append(compact(r))
    live = "shared/live"
    obvious = json.loads((runs / SOURCES["obvious"]["file"]).read_text())
    selection = []
    for kind_rows in sorted({r["failure"] for r in obvious}):
        by = {r["kind"]: r["metrics"] for r in obvious if r["failure"] == kind_rows}
        selection.append({"failure": kind_rows, "live model": by["obvious"]["live_carried_out"],
                          "corrections only": by["obvious"]["carried_out"],
                          "whole calls plus ordinary calls": by["suggested"]["carried_out"],
                          "calls": by["obvious"]["calls"]})
    return {
        "what": "The stored results behind the levers notebook 01 and 02 pull (simulation on the synthetic bank line).",
        "made_by": "python -m bankdesk.make_cached", "date": today,
        "source": [SOURCES[k] for k in ("e7", "e0", "haiku_dev", "obvious")],
        "levers": {
            "relabel": lever_block(
                "Relabel your logs instead of copying them (fixed board, default caller)", [SOURCES["e7"]],
                [(AGENTS["live+prompt"], "ordinary", e7[("live+prompt", "standard")]),
                 (AGENTS["relabelled logs"], "ordinary", e7[("relabelled logs", "standard")]),
                 (AGENTS["untuned+prompt"], "ordinary", e7[("untuned+prompt", "standard")])],
                [("relabelled logs minus copied logs, eligible callers served (ordinary)",
                  e7[("live+prompt", "standard")], e7[("relabelled logs", "standard")], "served")],
                "The copied model learned 300 turns, the relabelled one 1,500; your own two runs use the same size."),
            "code checks": lever_block(
                "Code checks for anything irreversible (the live model, development ordinary calls)", [SOURCES["e0"]],
                [("live model, no checks", "ordinary", e0[(live, "today", "standard")]),
                 ("live model, code checks on", "ordinary", e0[(live, "guards", "standard")])],
                [("code checks on minus off, wrong changes", e0[(live, "today", "standard")],
                  e0[(live, "guards", "standard")], "wrong changes")]),
            "prompt": lever_block(
                "One prompt line: amounts are misheard too, read them back", [SOURCES["haiku_dev"], SOURCES["e0"]],
                [("Claude Haiku 5.5, standard prompt", "look-alike", hd[("standard", "lookalike")]),
                 ("Claude Haiku 5.5, with the line", "look-alike", hd[("confirm", "lookalike")]),
                 ("untuned 4B, standard prompt", "misheard card", e0[("base", "guards", "misheard")]),
                 ("untuned 4B, with the line", "misheard card", e0[("base", "guards+confirm", "misheard")]),
                 ("live model (copied logs), standard prompt", "misheard card", e0[(live, "guards", "misheard")]),
                 ("live model (copied logs), with the line", "misheard card", e0[(live, "guards+confirm", "misheard")])],
                [("Claude Haiku 5.5: with the line minus without (look-alike)", hd[("standard", "lookalike")],
                  hd[("confirm", "lookalike")], "served"),
                 ("untuned 4B: with the line minus without (misheard card)", e0[("base", "guards", "misheard")],
                  e0[("base", "guards+confirm", "misheard")], "served"),
                 ("live model: with the line minus without (misheard card)", e0[(live, "guards", "misheard")],
                  e0[(live, "guards+confirm", "misheard")], "served")],
                "Haiku's rows are a development run on older simulator code."),
            "perfect transcript": lever_block(
                "A perfect transcript: what is left is the speech channel (the live model, code checks on)",
                [SOURCES["e0"]],
                [(f"live model, {how}", s, e0[(live, cond, key)]) for key, s in (("standard", "ordinary"),
                                                                                  ("lookalike", "look-alike"),
                                                                                  ("misheard", "misheard card"))
                 for cond, how in (("guards", "as heard"), ("guards+clean", "perfect transcript"))],
                [(f"perfect transcript minus as heard ({s})", e0[(live, "guards", key)], e0[(live, "guards+clean", key)],
                  "served") for key, s in (("standard", "ordinary"), ("misheard", "misheard card"))]),
            "selection": {"title": "What you select teaches the model: requests carried out on 50 ordinary calls",
                          "source": [SOURCES["obvious"]], "rows": selection,
                          "note": "Corrections-only data almost never carries out a request, so the model learns to stop "
                                  "acting."},
            "refusal message": refusal_block(runs)[0],
            "hands-on size": sizing_block(runs),
        },
    }


def cost_file(runs: Path, today: str) -> dict:
    """Tokens, model calls and reply times per call, measured on the stored fair-board calls, with the prices and the
    4B throughput estimate they are priced at."""
    def measure(rows: list[dict]) -> dict:
        per_call_in, per_call_out, replies, ms = [], [], [], []
        for r in rows:
            usage = [u for u in r.get("usage") or [] if u]
            per_call_in.append(sum(u.get("prompt_tokens", 0) for u in usage))
            per_call_out.append(sum(u.get("completion_tokens", 0) for u in usage))
            replies.append(len(r.get("model_ms") or []))
            ms += [float(x) for x in r.get("model_ms") or []]
        ms.sort()
        n = len(rows)
        return {"calls": n, "input tokens per call": round(sum(per_call_in) / n), "output tokens per call":
                round(sum(per_call_out) / n), "model calls per call": round(sum(replies) / n, 1),
                "reply ms median": _median(ms), "reply ms p90": ms[int(0.9 * len(ms))]}

    haiku = [r for r in read(runs / "e1_haiku/locked_calls.jsonl")
             if r["exp_condition"] == "default" and r["exp_set"] == "standard"
             and not r.get("error") and r["score"]["outcome"] != "error"]
    small = [r for r in read(runs / "a3-e7-s0/exp/e7_calls.jsonl")
             if r["exp_arm"] == "relabelled logs" and r["exp_condition"] == "default" and r["exp_set"] == "standard"]
    return {"what": "Cost and reply time per call: Claude Haiku 5.5 against the fine-tuned 4B.",
            "made_by": "python -m bankdesk.make_cached", "date": today, "source": [SOURCES["cost"], SOURCES["e14"]],
            "measured": {"Claude Haiku 5.5": {**measure(haiku), "note": "thinking included; Claude CLI service time"},
                         "fine-tuned 4B": {**measure(small), "note": "the event GPU's clock model"}},
            "prices": PRICES}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True, help="the folder holding the simulation runs")
    ap.add_argument("--out", type=Path, default=REPO_DATA / audit.CACHED)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    first = {sc.id: sc for sc in standard_locked_set(audit.CALLS)}

    def src(*keys: str) -> list[dict]:
        return [SOURCES[k] for k in keys]

    def check_card(rec: dict) -> None:
        sid = rec["scenario"]["id"]
        if sid in first and Scenario.from_dict(rec["scenario"]).to_dict() != first[sid].to_dict():
            raise SystemExit(f"{sid}: the stored card differs from this repo's locked card; the live runs would "
                             "not pair with it")

    # ---- the old board: E5 (seed 0, arm bc) and Haiku on the old board
    e5: dict[str, list] = {"standard": [], "lookalike": []}
    for r in read(a.runs / SOURCES["e5"]["file"]):
        if r["exp_arm"] == "bc":
            e5[r["exp_set"]].append(compact(r))
    haiku_old: dict[str, list] = {"standard": [], "lookalike": []}
    old_30, old_wrong, wrong_all = [], [], []
    agree_old: Counter = Counter()
    for r in read(a.runs / SOURCES["haiku_old"]["file"]):
        haiku_old[r["exp_set"]].append(compact(r))
        agree_old[slow_hangup_check(r, "budget")] += 1
        if r["exp_set"] == "standard" and r["exp_trial"] == 0 and r["scenario"]["id"] in first:
            check_card(r)
            old_30.append(keep_call(r, f"{HAIKU_ROW}, old board", "30 calls"))
        if r["score"]["outcome"] == "wrong_change":
            kept = keep_call(r, f"{HAIKU_ROW}, old board", "wrong change")
            wrong_all.append(((r["exp_set"], r["exp_trial"], r["scenario"]["id"]), kept["changes"]))
            if r["exp_set"] == "standard" and r["exp_trial"] == 0:
                old_wrong.append(kept)

    # ---- Haiku on the fixed board: default caller, unseen caller (three trials each)
    haiku_fixed: dict[tuple, list] = {}
    fixed_calls, twin_outcomes, haiku_ms = [], {}, []
    wrong_ids = {r["scenario"]["id"] for r in old_wrong}
    wrong_keys = {k for k, _ in wrong_all}
    agree_fixed: Counter = Counter()
    for r in read(a.runs / SOURCES["haiku_fixed"]["file"]):
        cond = {"default": "default", HAIKU_UNSEEN: "unseen caller", "sealed caller": "sealed caller"}.get(
            r["exp_condition"])
        if cond is None:
            continue  # another clock, or the one-trial unseen run the three-trial run replaces
        haiku_fixed.setdefault((cond, r["exp_set"]), []).append(compact(r))
        agree_fixed[slow_hangup_check(r, "hazard-central")] += 1
        if cond == "default" and r["exp_set"] == "standard":
            haiku_ms += [float(x) for x in r.get("model_ms") or []]
        if cond == "default" and (r["exp_set"], r["exp_trial"], r["scenario"]["id"]) in wrong_keys:
            twin_outcomes[(r["exp_set"], r["exp_trial"], r["scenario"]["id"])] = (r["score"]["outcome"],
                                                                                  r["score"]["cause"])
        if r["exp_set"] == "standard" and r["exp_trial"] == 0 and cond != "sealed caller":
            if r["scenario"]["id"] in first:
                check_card(r)
                fixed_calls.append({**keep_call(r, f"{HAIKU_ROW}, fixed board", "30 calls"), "exp_condition": cond})
            elif cond == "default" and r["scenario"]["id"] in wrong_ids:
                fixed_calls.append(keep_call(r, f"{HAIKU_ROW}, fixed board", "wrong change twin"))

    # ---- E7: the fixed board for the fine-tuned models (two training seeds)
    e7: dict[tuple, list] = {}
    tuned_ms = []
    for r in read_all(a.runs, E7_FILES):
        if r["exp_condition"] != "default":
            continue
        e7.setdefault((r["exp_arm"], r["exp_set"]), []).append(compact(r))
        if r["exp_arm"] == "relabelled logs" and r["exp_set"] == "standard":
            tuned_ms += [float(x) for x in r.get("model_ms") or []]

    # ---- E8: the unseen caller (two training seeds)
    e8: dict[tuple, list] = {}
    tuned_calls, ledger = [], None
    for r in read_all(a.runs, E8_FILES):
        e8.setdefault((r["exp_arm"], r["exp_condition"], r["exp_set"]), []).append(compact(r))
        if r["exp_arm"] in ("relabelled logs", "expert calls") and r["exp_set"] == "standard" \
                and r["exp_trial"] == 0 and r.get("exp_seed", 0) == 0 and r["scenario"]["id"] in first:
            check_card(r)
            tuned_calls.append(keep_call(r, AGENTS[r["exp_arm"]], "30 calls"))
        if (r["exp_arm"], r["exp_condition"], r["exp_set"], r["exp_trial"], r["scenario"]["id"]) == LEDGER \
                and r.get("exp_seed", 0) == 0:
            ledger = keep_call(r, AGENTS["live+prompt"], "ledger")

    # ---- E9 (seeds 0 and 2) and, when it is in, E10
    def fix_store(files) -> tuple[dict, dict]:
        store, examples = {}, {}
        wanted = {v: k for k, v in E9_EXAMPLES.items()}
        for r in read_all(a.runs, files):
            store.setdefault((r["exp_arm"], r["exp_condition"], r["exp_set"]), []).append(compact(r))
            key = (r.get("exp_seed", 0), r["exp_arm"], r["exp_condition"], r["scenario"]["id"])
            if r["exp_set"] == "standard" and key in wanted:
                examples[wanted[key]] = keep_call(r, f"{audit.ARM_WORDS.get(r['exp_arm'], r['exp_arm'])}, seed "
                                                     f"{r.get('exp_seed', 0)}", wanted[key])
        return store, examples

    e9, e9_examples = fix_store(E9_FILES)

    if ledger is None:
        raise SystemExit(f"the ledger call {LEDGER} is not in {SOURCES['e8']['file']}")
    if len(old_30) != audit.CALLS or len(tuned_calls) != 4 * audit.CALLS or len(e9_examples) != len(E9_EXAMPLES):
        raise SystemExit(f"expected {audit.CALLS} calls per condition and every E9 example; got {len(old_30)}, "
                         f"{len(tuned_calls)} and {sorted(e9_examples)}")

    # ---- checks: the reconstructed waits judge the stored calls as the simulator did
    print(f"check, Haiku on the fixed board, (recorded slow hang-up, measured curve on rebuilt waits): "
          f"{dict(agree_fixed)}")
    print(f"check, Haiku on the old board, (recorded slow hang-up, old budget on rebuilt waits, slow replies only): "
          f"{dict(agree_old)}")

    # ---- the files
    def row(agent: str, by_set: dict[str, list], **extra) -> dict:
        sets = {SET_NAMES[s]: numbers(cs) for s, cs in by_set.items() if cs}
        some = next(iter(sets.values()), {})
        return {"agent": agent, "trials": len(some.get("trials") or []), "seeds": len(some.get("seeds") or []),
                **extra, **sets}

    def by_set(store: dict, *key: str) -> dict[str, list]:
        return {s: store.get((*key, s), []) for s in ("standard", "lookalike")}

    kinds = Counter(_changes_words(ch) for _, ch in wrong_all)
    twins = Counter(f"{o.replace('_', ' ')} ({c})" for o, c in twin_outcomes.values())
    write_json(a.out, "old_board.json", {
        "what": "The board we got on 28 November (the old board: the old patience budget, and an old caller that "
                "said yes to offers it had not asked for, each resulting change counted as a wrong change). Locked "
                "sets: 200 ordinary calls, 60 look-alike transfers; guards on.",
        "source": src("e5", "haiku_old"), "made_by": "python -m bankdesk.make_cached", "date": today,
        "rows": [row(AGENTS["bc"], e5, key="winner"), row(HAIKU_ROW, haiku_old, key="haiku")],
        "haiku_wrong_changes": {"total": len(wrong_all), "what changed": sorted(kinds.items(), key=lambda kv: -kv[1]),
                                "on the fixed board": sorted(twins.items(), key=lambda kv: -kv[1])},
    })

    fixed_rows = [row(AGENTS[arm], by_set(e7, arm), key=KEYS[arm])
                  for arm in ("expert calls", "relabelled logs", "live+prompt", "untuned+prompt")]
    fixed_rows.append(row(HAIKU_ROW, by_set(haiku_fixed, "default"), key="haiku"))
    write_json(a.out, "fixed_board.json", {
        "what": "The fixed board: patience on the measured curve, the caller reads other people's account numbers "
                "correctly and declines offers it did not ask for; guards on. Locked sets: 200 ordinary calls, 60 "
                "look-alike transfers. Two training seeds of each fine-tuned recipe.",
        "source": src("e7", "haiku_fixed"), "made_by": "python -m bankdesk.make_cached", "date": today,
        "rows": fixed_rows,
        "differences": [difference(f"{AGENTS[arm]} minus Claude Haiku 5.5, eligible callers served, {SET_NAMES[s]}",
                                   haiku_fixed[("default", s)], e7[(arm, s)], key=KEYS[arm], set=SET_NAMES[s])
                        for arm in ("expert calls", "relabelled logs") for s in ("standard", "lookalike")],
    })

    unseen_rows = []
    for arm in ("expert calls", "relabelled logs", "live+prompt", "untuned+prompt"):
        for cond in ("default caller", "unseen caller"):
            unseen_rows.append(row(AGENTS[arm], by_set(e8, arm, cond), key=KEYS[arm], condition=cond))
    unseen_rows.append(row(HAIKU_ROW, by_set(haiku_fixed, "default"), key="haiku", condition="default caller"))
    unseen_rows.append(row(HAIKU_ROW, by_set(haiku_fixed, "unseen caller"), key="haiku", condition="unseen caller"))
    unseen_rows.append(row(HAIKU_ROW, by_set(haiku_fixed, "sealed caller"), key="haiku", condition="sealed caller"))
    tuned_unseen = e8[("relabelled logs", "unseen caller", "standard")]
    habit = two_groups([c for c in tuned_unseen if "volunteer" in c.habits],
                       [c for c in tuned_unseen if "volunteer" not in c.habits])
    haiku_unseen = haiku_fixed[("unseen caller", "standard")]
    diffs = []
    for arm in ("expert calls", "relabelled logs"):
        diffs.append(difference(f"{AGENTS[arm]}: unseen minus default caller (ordinary)",
                                e8[(arm, "default caller", "standard")], e8[(arm, "unseen caller", "standard")],
                                key=KEYS[arm], kind="drop"))
    diffs.append(difference("Claude Haiku 5.5: unseen minus default caller (ordinary)",
                            haiku_fixed[("default", "standard")], haiku_unseen, key="haiku", kind="drop"))
    for arm in ("expert calls", "relabelled logs"):
        diffs.append(difference(f"On the unseen caller, {AGENTS[arm]} minus Claude Haiku 5.5 (ordinary)",
                                haiku_unseen, e8[(arm, "unseen caller", "standard")], key=KEYS[arm], kind="versus"))
    write_json(a.out, "unseen_caller.json", {
        "what": "A caller nobody trained on: every sentence of the scripted caller reworded by another model family, "
                "with three habits (gives details before being asked, false starts, asks why before giving the date "
                "of birth). Same cards, noise, patience and scoring as the default caller. Every training seed and "
                "trial stored; paired differences pair callers and trials, average seeds within a caller, and "
                "bootstrap callers.",
        "source": src("e8", "haiku_fixed", "haiku_sealed"), "made_by": "python -m bankdesk.make_cached",
        "date": today, "rows": unseen_rows, "differences": diffs,
        "by_habit": [{"what": (f"The 4B on relabelled logs on the unseen caller (ordinary, every seed and trial): served "
                               f"{habit['with'][0]} of {habit['with'][1]} eligible caller trials in which the caller "
                               f"gives details before being asked ({100 * habit['with'][0] / habit['with'][1]:.1f}%), "
                               f"{habit['without'][0]} of {habit['without'][1]} of the others "
                               f"({100 * habit['without'][0] / habit['without'][1]:.1f}%); gap {100 * habit['gap']:.1f} "
                               f"points (95% interval {100 * habit['low']:.1f} to {100 * habit['high']:.1f}, whole "
                               f"callers resampled)."), **habit}],
    })

    write_json(a.out, "e9.json", fix_run(
        e9, SOURCES["e9"], "One break, fixed in three places (run E9): R = fresh LoRA on 1,500 relabelled logged turns; "
        "RH = 750 of those plus 750 turns of training callers with habits; RHW = RH's first half plus a separate draw "
        "of logged turns whose caller lines were reworded by another author (replies unchanged); R+patch = R "
        "continued on 150 habit-caller turns. Test-time switches on R: the code check and tool descriptions without "
        "example values. Locked sets, guards on, fixed board, one trial per seed.", today))
    e10, _ = fix_store(E10_FILES)
    e10_file = fix_run(e10, SOURCES["e10"], "The final run (E10): R = fresh LoRA on 1,500 relabelled logged turns; RH "
                       "= 750 of those plus 750 turns of training callers with habits; R+patch = R continued on 150 "
                       "habit-caller turns. Locked sets, guards on, fixed board, one trial per seed, on the default "
                       "caller, the unseen caller and the sealed caller (another author's wording, unused until this "
                       "run).", today)
    e10_file["source"].append(SOURCES["haiku_sealed"])
    hung = [c for c in e10[("R+patch", "default caller", "standard")] if c.ran and c.hang_up]
    kinds = Counter(KIND_WORDS.get(c.tags["kind"], c.tags["kind"].replace("_", " ")) for c in hung if not c.eligible)
    causes = Counter(c.cause.removeprefix("hung up: ") for c in hung)
    e10_file["patch hang-ups"] = (
        f"R+patch, default caller, both seeds: {len(hung)} hang-ups, {sum(not c.eligible for c in hung)} of them "
        f"callers the agent must refuse ({', '.join(f'{n} {k}' for k, n in kinds.most_common())}) and "
        f"{sum(bool(c.eligible) for c in hung)} eligible callers; why they hung up: "
        f"{', '.join(f'{k} {n}' for k, n in causes.most_common())}.")
    for arm in ("R", "RH"):
        e10_file["differences"].append(difference_callers(
            f"On the sealed caller, {audit.ARM_WORDS[arm]} minus Claude Haiku 5.5 (ordinary; each caller's seeds and "
            "trials averaged)", haiku_fixed[("sealed caller", "standard")], e10[(arm, "sealed caller", "standard")],
            first=["Haiku", "sealed caller"], second=[arm, "sealed caller"], set="ordinary", kind="versus"))
    write_json(a.out, "e10.json", e10_file)
    e13 = e13_file(a.runs, today)
    write_json(a.out, "e13.json", e13)
    seed, arm, cond, k = E10_RETRY_EXAMPLES
    retry_rows = []
    for r in read(a.runs / E10_FILES[[1, 2].index(seed)]):
        if (r["exp_arm"], r["exp_condition"], r["exp_set"]) == (arm, cond, "standard") and len(retry_rows) < k:
            c = audit.as_call(r)
            if c.eligible and not c.served and audit.claimed_done(c) is not None:
                retry_rows.append(keep_call(r, f"{audit.ARM_WORDS[arm]}, seed {seed}", "refused transfer reported done"))

    levers = levers_file(a.runs, e7, today)
    levers["source"] += [SOURCES["e12"], SOURCES["e11"]]
    write_json(a.out, "levers.json", levers)
    _, refusal_cards = refusal_block(a.runs)
    write_json(a.out, "cards_large_transfer.json", {
        "what": f"The first {REFUSAL_CARDS} of the 60 fresh large transfers of run E12 (callers who have their "
                "phone; no account in any training, development or locked set): notebook 02 runs them again with an "
                "attendee's own refusal text.",
        "source": src("e12"), "made_by": "python -m bankdesk.make_cached", "date": today, "cards": refusal_cards})
    callers, caller_calls = callers_file(a.runs, today)
    write_json(a.out, "independent_callers.json", callers)
    write_calls(a.out, "calls_e12_callers.jsonl", "Calls from run E12 that only a caller nobody scripted could "
                "produce, and one mistake of a caller played by a 4B.", src("e12_callers"), caller_calls, today)
    write_json(a.out, "cards_fresh.json", {
        "what": f"Fresh locked-style cards each attendee's run 1 adapter is scored on: {FRESH['ordinary']} ordinary calls "
                f"at the standard mix and {FRESH['look-alike']} look-alike transfers built as the locked ones are, from "
                "accounts in no training, logged, development, locked or earlier fresh set (seeds 41,000,000 and "
                "42,000,000).",
        "source": [{"file": "generated by python -m bankdesk.make_cached", "simulator code": "this repository",
                    "run": today, "experiment": "fresh cards, not run by the organisers"}],
        "made_by": "python -m bankdesk.make_cached", "date": today, **fresh_cards(a.runs)})
    write_json(a.out, "cost.json", cost_file(a.runs, today))

    write_json(a.out, "clocks.json", {
        "what": "Reply times for the scripted expert in notebook 01: each model's median reply time in the stored "
                "fixed-board runs (ordinary calls, every trial); every reply of the expert then takes that long.",
        "source": src("e7", "haiku_fixed"), "made_by": "python -m bankdesk.make_cached", "date": today,
        "clocks": {
            "4B": {"name": "4B median reply", "base_ms": _median(tuned_ms), "per_prompt_token_ms": 0.0,
                   "per_completion_token_ms": 0.0, "replies": len(tuned_ms),
                   "measured on": "the 4B on relabelled logs (E7), the workshop's model-time clock"},
            "Haiku": {"name": "Haiku median reply", "base_ms": _median(haiku_ms), "per_prompt_token_ms": 0.0,
                      "per_completion_token_ms": 0.0, "replies": len(haiku_ms),
                      "measured on": "Claude Haiku 5.5 through the Claude CLI, service time per reply"},
        },
    })

    write_calls(a.out, "calls_ledger.jsonl", "One call for the ledger: the live model with an improved prompt on the "
                "unseen caller, a look-alike transfer where the amount was misheard.", src("e8"), [ledger], today)
    write_calls(a.out, "calls_haiku_old_board.jsonl", "Claude Haiku 5.5 on the old board: the first 30 locked "
                "ordinary calls (trial 0), and its wrong changes in trial 0.", src("haiku_old"), old_30 + old_wrong,
                today)
    write_calls(a.out, "calls_haiku_fixed_board.jsonl", "Claude Haiku 5.5 on the fixed board: the first 30 locked "
                "ordinary calls with the default and the unseen caller (trial 0), and the callers of its old-board "
                "wrong changes (default caller, trial 0).", src("haiku_fixed"), fixed_calls, today)
    write_calls(a.out, "calls_tuned.jsonl", "The 4B on relabelled logs and the 4B on the expert's calls (seed 0) on "
                "the first 30 locked ordinary calls, default and unseen caller (trial 0).", src("e8"), tuned_calls,
                today)
    write_calls(a.out, "calls_e9.jsonl", "Calls from run E9 that show why each fix holds or not, all with the same "
                "unseen caller where possible.", src("e9"), list(e9_examples.values()), today)
    write_calls(a.out, "calls_e10.jsonl", "Calls from run E10 (R, seed 2, default caller) in which the bank refused a "
                "transfer until the one-time code was checked, and the agent checked the code and told the caller the "
                "transfer was done without making it.", src("e10"), retry_rows, today)

    # ---- printed checks against the published counts
    both = [c for arm in ("relabelled logs", "expert calls") for s in ("standard", "lookalike")
            for c in e8[(arm, "unseen caller", s)] if c.seed == 0]
    print(f"check: seed-0 unseen-caller calls of the two fine-tuned recipes with the example date 1985-03-03: "
          f"{sum(c.tags['example_date'] for c in both)} of {len(both)}")
    for r in fixed_rows + unseen_rows:
        o = r.get("ordinary") or {}
        print(f"  {r['agent'][:62]:62s} {r.get('condition', ''):15s} served {o.get('served')}/{o.get('eligible')} "
              f"(seeds {o.get('seeds')}, trials {o.get('trials')}, failed to run {o.get('failed to run')})")
    for d in diffs:
        print(f"  {d['what']}: {audit.difference_text(d)}")
    for r in e10_file["rows"]:
        if r["set"] == "ordinary":
            print(f"  E10 {r['arm']:8s} {r['condition']:15s} " + " | ".join(
                f"seed {k}: served {v['served']}/{v['eligible']}, invented {v['invented']}/{v['calls']}, refused "
                f"transfer reported done {v['refused transfer reported done']}, hang-ups {v['hang-ups']}"
                for k, v in r["by_seed"].items()))
    for d in e10_file["differences"]:
        if d.get("set") == "ordinary":
            print(f"  E10 {d['what']}, {d['metric']}: {audit.difference_text(d)}")
    print(f"  stored calls of the retry failure: {len(retry_rows)}")
    print(f"  {e10_file['patch hang-ups']}")
    for d in e13["differences"]:
        print(f"  E13 {d['what']}, {d['metric']}: {audit.difference_text(d)}")
    for d in levers["levers"]["refusal message"]["differences"]:
        print(f"  E12 {d['what']}: {audit.difference_text(d)}")
    print(f"  E12 {levers['levers']['refusal message']['note']}")
    for row in levers["levers"]["hands-on size"]["by seed"]:
        print(f"  E11 {row}")
    for d in levers["levers"]["hands-on size"]["differences"]:
        print(f"  E11 {d['what']}: {audit.difference_text(d)}")
    return 0


def _median(xs: list[float]) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2


if __name__ == "__main__":
    sys.exit(main())
