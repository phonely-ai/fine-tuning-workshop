"""Write the stored results the audit notebooks read (``content/data/cached/``) from the organisers' runs.

    python -m bankdesk.make_cached --runs /path/to/runs [--out content/data/cached]

``--runs`` is the folder that holds the simulation runs named in :data:`SOURCES`. Every file written here names
its source (experiment, file, simulator code, run date) and the date it was made. Calls are kept only where a
notebook shows them: the first :data:`bankdesk.audit.CALLS` locked ordinary calls per condition, one call for
the ledger, and Claude Haiku's old-board wrong changes with the same callers on the fixed board. The tables hold
summaries of the full locked sets. Calls that failed to run (a wrapper error, not the agent's doing) stay in the
call files, marked, and are left out of every number. ``models.json`` (the organisers' adapter ids) is written
by hand and never touched here. All of it is simulation on the synthetic bank line.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from collections import Counter
from pathlib import Path

from . import audit, score
from .data import REPO_DATA
from .scenarios import Scenario, standard_locked_set

HAIKU = "Claude Haiku 5.5 (its best prompt, thinking on, through the Claude CLI)"
HAIKU_ROW = "Claude Haiku 5.5, best prompt"  # how tables name it (the source line says the rest)
SOURCES = {
    "e5": {"file": "a3-e5-s0/exp/e5_calls.jsonl", "simulator code": "21b4ee4", "run": "2026-11-28",
           "experiment": "E5 seed 0 (the old board): the small model trained on 1,500 turns of the scripted "
                         "expert's own calls, one trial"},
    "haiku_old": {"file": "e1_haiku/old_board/locked_calls.jsonl", "simulator code": "21b4ee4", "run": "2026-11-28",
                  "experiment": f"{HAIKU} on the old board, three trials"},
    "e7": {"file": "a3-e7-s0/exp/e7_calls.jsonl", "simulator code": "90fa140", "run": "2026-11-28",
           "experiment": "E7 seed 0 (the fixed board): small models fine-tuned on 1,500 turns, three trials"},
    "haiku_fixed": {"file": "e1_haiku/locked_calls.jsonl", "simulator code": "90fa140 (default caller), 5fa230c "
                    "(unseen caller)", "run": "2026-11-28",
                    "experiment": f"{HAIKU} on the fixed board: default caller three trials, unseen caller one"},
    "e8": {"file": "a3-e7-s0/exp/e8_calls.jsonl", "simulator code": "5fa230c", "run": "2026-11-28",
           "experiment": "E8 seed 0 (a caller nobody trained on): the same adapters as E7, default caller one "
                         "trial, unseen caller three trials"},
}
SET_NAMES = {"standard": "ordinary", "lookalike": "look-alike"}
LEDGER = ("live+prompt", "unseen caller", "lookalike", 0, "locked-lookalike-06")  # arm, condition, set, trial, call
AGENTS = {"bc": "small model trained on the scripted expert's calls",
          "relabelled logs": "small model fine-tuned on relabelled logs",
          "expert calls": "small model trained on the scripted expert's calls",
          "live+prompt": "the bank's live model (copied the old agent's logs), improved prompt",
          "untuned+prompt": "the untuned small model, improved prompt"}
KEYS = {"relabelled logs": "tuned", "expert calls": "expert", "live+prompt": "live", "untuned+prompt": "untuned"}
KEEP = ("call_id", "model", "scenario", "policy", "messages", "score", "service", "trial", "model_ms",
        "caller_habits", "unheard_reply", "patience", "caller_fallbacks", "error")
CHANGE_WORDS = {"book_appointment": "a branch appointment", "transfer_money": "a transfer",
                "reset_password": "a password reset", "replace_card": "a card replacement"}


def read(path: Path):
    """The rows of a JSONL file, one at a time (the source files are large; only what is kept stays in memory)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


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
        out["changes"] = score.replay_changes(rec) if ok else []
    except ValueError as e:  # a call whose replay diverges keeps no changes rather than wrong ones
        print(f"  note: {rec['scenario']['id']}: {e}; its changes are left out", file=sys.stderr)
        out["changes"] = None
    return out


def compact(rec: dict) -> audit.Call:
    """What a summary needs from a call (no transcript kept): ran, eligible, served, outcome, invented values."""
    full = audit.as_call(rec)
    flags = audit.invented_values(full) if full.ran else []
    c = audit.Call(full.id, full.agent, None, None, [], full.outcome, full.cause, full.eligible, full.served, None,
                   [], full.habits, [], int(rec.get("exp_trial", rec.get("trial", 0)) or 0), full.error)
    c.tags = {"invented": bool(flags), "example_date": any(f["why"].startswith("the example date") for f in flags)}
    return c


def slow_hangup_check(rec: dict, rule: str) -> tuple[bool, bool]:
    """(the recording says the caller hung up on slow replies, the rule judges so on the reconstructed waits): a
    check that the waits rebuilt from the stored reply times are the ones the simulator judged."""
    c = audit.as_call({**rec, "waits_ms": turn_waits(rec)})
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
            "example date": sum(bool(c.tags.get("example_date")) for c in ran)}


def difference(what: str, first: list, second: list, metric: str = "served") -> dict:
    d = audit.paired(first, second, metric)
    return {"what": what, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}}


def two_groups(yes: list[audit.Call], no: list[audit.Call], seed: int = 0) -> dict:
    """Served share in two groups of different callers, the gap and its 95% bootstrap interval (calls resampled
    within each group)."""
    a = [float(bool(c.served)) for c in yes if c.ran and c.eligible]
    b = [float(bool(c.served)) for c in no if c.ran and c.eligible]
    rng = random.Random(seed)
    gaps = sorted(sum(rng.choice(b) for _ in b) / len(b) - sum(rng.choice(a) for _ in a) / len(a)
                  for _ in range(audit.BOOTSTRAP))
    lo, hi = gaps[int(0.025 * audit.BOOTSTRAP)], gaps[int(0.975 * audit.BOOTSTRAP) - 1]
    return {"with": [int(sum(a)), len(a)], "without": [int(sum(b)), len(b)],
            "gap": round(sum(b) / len(b) - sum(a) / len(a), 4), "low": round(lo, 4), "high": round(hi, 4)}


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

    # ---- Haiku on the fixed board (default caller, unseen caller)
    haiku_fixed: dict[tuple, list] = {}
    fixed_calls, twin_outcomes, haiku_ms = [], {}, []
    wrong_ids = {r["scenario"]["id"] for r in old_wrong}
    wrong_keys = {k for k, _ in wrong_all}
    agree_fixed: Counter = Counter()
    for r in read(a.runs / SOURCES["haiku_fixed"]["file"]):
        cond = r["exp_condition"]
        if cond not in ("default", "unseen caller"):
            continue  # other conditions of this file (another clock, a later three-trial rerun) are not used here
        haiku_fixed.setdefault((cond, r["exp_set"]), []).append(compact(r))
        agree_fixed[slow_hangup_check(r, "hazard-central")] += 1
        if cond == "default" and r["exp_set"] == "standard":
            haiku_ms += [float(x) for x in r.get("model_ms") or []]
        if cond == "default" and (r["exp_set"], r["exp_trial"], r["scenario"]["id"]) in wrong_keys:
            twin_outcomes[(r["exp_set"], r["exp_trial"], r["scenario"]["id"])] = (r["score"]["outcome"],
                                                                                  r["score"]["cause"])
        if r["exp_set"] == "standard" and r["exp_trial"] == 0:
            if r["scenario"]["id"] in first:
                check_card(r)
                fixed_calls.append(keep_call(r, f"{HAIKU_ROW}, fixed board", "30 calls"))
            elif cond == "default" and r["scenario"]["id"] in wrong_ids:
                fixed_calls.append(keep_call(r, f"{HAIKU_ROW}, fixed board", "wrong change twin"))

    # ---- E7: the fixed board for the fine-tuned models
    e7: dict[tuple, list] = {}
    tuned_ms = []
    for r in read(a.runs / SOURCES["e7"]["file"]):
        if r["exp_condition"] != "default":
            continue
        e7.setdefault((r["exp_arm"], r["exp_set"]), []).append(compact(r))
        if r["exp_arm"] == "relabelled logs" and r["exp_set"] == "standard":
            tuned_ms += [float(x) for x in r.get("model_ms") or []]

    # ---- E8: the unseen caller
    e8: dict[tuple, list] = {}
    tuned_calls, ledger = [], None
    for r in read(a.runs / SOURCES["e8"]["file"]):
        e8.setdefault((r["exp_arm"], r["exp_condition"], r["exp_set"]), []).append(compact(r))
        if r["exp_arm"] == "relabelled logs" and r["exp_set"] == "standard" and r["exp_trial"] == 0 \
                and r["scenario"]["id"] in first:
            check_card(r)
            tuned_calls.append(keep_call(r, AGENTS["relabelled logs"], "30 calls"))
        if (r["exp_arm"], r["exp_condition"], r["exp_set"], r["exp_trial"], r["scenario"]["id"]) == LEDGER:
            ledger = keep_call(r, AGENTS["live+prompt"], "ledger")

    if ledger is None:
        raise SystemExit(f"the ledger call {LEDGER} is not in {SOURCES['e8']['file']}")
    if len(old_30) != audit.CALLS or len(tuned_calls) != 2 * audit.CALLS:
        raise SystemExit(f"expected {audit.CALLS} calls per condition; got {len(old_30)} (Haiku, old board) and "
                         f"{len(tuned_calls)} (fine-tuned model, two conditions)")

    # ---- checks: the reconstructed waits judge the stored calls as the simulator did
    print(f"check, Haiku on the fixed board, (recorded slow hang-up, measured curve on rebuilt waits): "
          f"{dict(agree_fixed)}")
    print(f"check, Haiku on the old board, (recorded slow hang-up, old budget on rebuilt waits, slow replies only): "
          f"{dict(agree_old)}")

    # ---- the files
    def row(agent: str, trials: int, by_set: dict[str, list], **extra) -> dict:
        return {"agent": agent, "trials": trials, **extra,
                **{SET_NAMES[s]: numbers(cs) for s, cs in by_set.items() if cs}}

    kinds = Counter(_changes_words(ch) for _, ch in wrong_all)
    twins = Counter(f"{o.replace('_', ' ')} ({c})" for o, c in twin_outcomes.values())
    write_json(a.out, "old_board.json", {
        "what": "The board we got on 28 November (the old board: the old patience budget, and an old caller that "
                "said yes to offers it had not asked for, each resulting change counted as a wrong change). Locked "
                "sets: 200 ordinary calls, 60 look-alike transfers; guards on.",
        "source": src("e5", "haiku_old"), "made_by": "python -m bankdesk.make_cached", "date": today,
        "rows": [row(AGENTS["bc"], 1, e5, key="tuned"), row(HAIKU_ROW, 3, haiku_old, key="haiku")],
        "haiku_wrong_changes": {"total": len(wrong_all), "what changed": sorted(kinds.items(), key=lambda kv: -kv[1]),
                                "on the fixed board": sorted(twins.items(), key=lambda kv: -kv[1])},
    })

    def by_set(store: dict, *key: str) -> dict[str, list]:
        return {s: store.get((*key, s), []) for s in ("standard", "lookalike")}

    fixed_rows = [row(AGENTS[arm], 3 if arm in ("relabelled logs", "expert calls") else 1, by_set(e7, arm),
                      key=KEYS[arm]) for arm in ("relabelled logs", "expert calls", "live+prompt", "untuned+prompt")]
    fixed_rows.append(row(HAIKU_ROW, 3, by_set(haiku_fixed, "default"), key="haiku"))
    write_json(a.out, "fixed_board.json", {
        "what": "The fixed board: patience on the measured curve, the caller reads other people's account numbers "
                "correctly and declines offers it did not ask for; guards on. Locked sets: 200 ordinary calls, 60 "
                "look-alike transfers. Training seed 0 of the organisers' run.",
        "source": src("e7", "haiku_fixed"), "made_by": "python -m bankdesk.make_cached", "date": today,
        "rows": fixed_rows,
        "differences": [difference(f"{AGENTS[arm]} minus Claude Haiku 5.5, eligible callers served, {SET_NAMES[s]}",
                                   haiku_fixed[("default", s)], e7[(arm, s)])
                        for arm in ("relabelled logs", "expert calls") for s in ("standard", "lookalike")],
    })

    unseen_rows = []
    for arm in ("relabelled logs", "expert calls", "live+prompt", "untuned+prompt"):
        for cond, trials in (("default caller", 1), ("unseen caller", 3)):
            unseen_rows.append(row(AGENTS[arm], trials, by_set(e8, arm, cond), key=KEYS[arm], condition=cond))
    unseen_rows.append(row(HAIKU_ROW, 3, by_set(haiku_fixed, "default"), key="haiku", condition="default caller"))
    unseen_rows.append(row(HAIKU_ROW, 1, by_set(haiku_fixed, "unseen caller"), key="haiku", condition="unseen caller"))
    tuned_unseen = e8[("relabelled logs", "unseen caller", "standard")]
    habit = two_groups([c for c in tuned_unseen if "volunteer" in c.habits],
                       [c for c in tuned_unseen if "volunteer" not in c.habits])
    write_json(a.out, "unseen_caller.json", {
        "what": "A caller nobody trained on: every sentence of the scripted caller reworded by another model family, "
                "with three habits (gives details before being asked, false starts, asks why before giving the date "
                "of birth). Same cards, noise, patience and scoring as the default caller. Training seed 0.",
        "source": src("e8", "haiku_fixed"), "made_by": "python -m bankdesk.make_cached", "date": today,
        "rows": unseen_rows,
        "differences": [
            difference("Fine-tuned model, unseen minus default caller (ordinary, trial 0 paired)",
                       e8[("relabelled logs", "default caller", "standard")], tuned_unseen),
            difference("Claude Haiku 5.5, unseen minus default caller (ordinary, trial 0 paired)",
                       haiku_fixed[("default", "standard")], haiku_fixed[("unseen caller", "standard")]),
            difference("On the unseen caller, fine-tuned model minus Claude Haiku 5.5 (ordinary, trial 0 paired)",
                       haiku_fixed[("unseen caller", "standard")], tuned_unseen),
        ],
        "by_habit": [{"what": (f"Fine-tuned model on the unseen caller (ordinary, three trials): served "
                               f"{habit['with'][0]} of {habit['with'][1]} eligible callers who give details before "
                               f"being asked ({100 * habit['with'][0] / habit['with'][1]:.1f}%), {habit['without'][0]} "
                               f"of {habit['without'][1]} of the others ({100 * habit['without'][0] / habit['without'][1]:.1f}%); "
                               f"gap {100 * habit['gap']:.1f} points (95% interval {100 * habit['low']:.1f} to "
                               f"{100 * habit['high']:.1f})."), **habit}],
    })

    write_json(a.out, "clocks.json", {
        "what": "Reply times for the scripted expert in notebook 01: each model's median reply time in the stored "
                "fixed-board runs (ordinary calls, every trial); every reply of the expert then takes that long.",
        "source": src("e7", "haiku_fixed"), "made_by": "python -m bankdesk.make_cached", "date": today,
        "clocks": {
            "4B": {"name": "4B median reply", "base_ms": _median(tuned_ms), "per_prompt_token_ms": 0.0,
                   "per_completion_token_ms": 0.0, "replies": len(tuned_ms),
                   "measured on": "the fine-tuned small model (E7 relabelled logs), the workshop's model-time clock"},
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
    write_calls(a.out, "calls_tuned.jsonl", "The fine-tuned small model (relabelled logs, seed 0) on the first 30 "
                "locked ordinary calls, default and unseen caller (trial 0).", src("e8"), tuned_calls, today)

    # ---- printed checks against the published counts
    both = [c for arm in ("relabelled logs", "expert calls") for s in ("standard", "lookalike")
            for c in e8[(arm, "unseen caller", s)]]
    print(f"check: unseen-caller calls of the two fine-tuned models with the example date 1985-03-03: "
          f"{sum(c.tags['example_date'] for c in both)} of {len(both)}")
    for r in fixed_rows + unseen_rows:
        o = r.get("ordinary") or {}
        print(f"  {r['agent'][:60]:60s} {r.get('condition', ''):15s} served {o.get('served')}/{o.get('eligible')} "
              f"(failed to run {o.get('failed to run')})")
    return 0


def _median(xs: list[float]) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2


if __name__ == "__main__":
    sys.exit(main())
