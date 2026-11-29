"""Small helpers that keep the notebooks short: tables, rankings, predictions, training, printing.

Everything that talks to the workshop service imports ``workshop`` lazily, so this module also loads
where the SDK is not installed.
"""

from __future__ import annotations

import hashlib
import math
import re
import textwrap
from collections import Counter
from typing import Any

from . import recipes, score, sim
from .policy import RULE_CHANGE, STANDARD, Policy, system_prompt
from .recipes import Examples
from .scenarios import Scenario, eval_set, should_refuse

SETUP_NAMES = {
    "standard": "the standard prompt",
    "long_prompt": "one long prompt with every rule and examples",
    "workflow": "a workflow: one short prompt per step (identify, handle, wrap up)",
    "code_checks": "a short prompt plus policy checks in code",
}
LAB_SETUPS = ("long_prompt", "workflow", "code_checks")
AGENTS = ("claude", "base", "approve-everything")
FIX_PLACES = ("prompt", "workflow", "code-check", "training-data", "weights")
MAX_NAME = 48  # adapter names: 1 to 48 lowercase letters, digits or dashes


def _ws():
    import workshop

    return workshop


def _r(x: float, nd: int = 2) -> float | None:
    """Round, keeping 'no data' (NaN) as None instead of failing."""
    return None if math.isnan(x) else (round(x) if nd == 0 else round(x, nd))


def _money(x: float | None) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"${x:+.2f}"


def _missing(x: Any) -> bool:
    """None or NaN (a metric someone did not post)."""
    return x is None or (isinstance(x, float) and math.isnan(x))


# ---------------------------------------------------------------------------------------------
# 00: who am I, the pool, the base model, a scenario card
# ---------------------------------------------------------------------------------------------


def base_model_id() -> str:
    """The base model's full id, as the workshop service reports it (``ws.status()["base_model"]``)."""
    return str(_ws().status().get("base_model") or "the base model")


def short_model_name(model_id: str) -> str:
    """A short display name: ``Qwen/Qwen3-4B-Instruct-2507`` -> ``Qwen3-4B``."""
    name = model_id.split("/")[-1]
    parts = name.split("-")
    for i, p in enumerate(parts):
        if re.fullmatch(r"\d+(\.\d+)?[BbMm]", p):
            return "-".join(parts[: i + 1])
    return name


def model_size_words(model_id: str) -> str | None:
    """``Qwen3-4B`` -> ``about 4 billion parameters`` (None if the name does not say)."""
    for p in model_id.split("/")[-1].split("-"):
        m = re.fullmatch(r"(\d+(?:\.\d+)?)([BbMm])", p)
        if m:
            unit = "billion" if m.group(2) in "Bb" else "million"
            return f"about {m.group(1)} {unit} parameters"
    return None


def show_base_model() -> None:
    """One line: which open model you will train, and how big it is."""
    full = base_model_id()
    size = model_size_words(full)
    print(f"The base model today: {short_model_name(full)} ({full})" + (f", {size}." if size else "."))


DEV_CALLS = 12  # calls per test set when the API does not say (a laptop, tests)


def event_calls() -> int:
    """Calls per test set at this event, as the organisers set it (``EVENT_CALLS`` on the hub: 50 at the
    event, 12 on a laptop). Every notebook uses this one number."""
    try:
        n = int(_ws().status().get("event_calls") or DEV_CALLS)
    except Exception:  # noqa: BLE001 - no API: the laptop default
        n = DEV_CALLS
    return max(1, n)


def _wait_words(seconds: float | None) -> str:
    """A queue wait in plain words ("under a minute", "about 4 min"); "" if unknown (as workshop.jobs says it)."""
    if seconds is None:
        return ""
    if seconds < 60:
        return "under a minute"
    minutes = round(seconds / 60)
    return f"about {minutes} min" if minutes < 60 else f"about {minutes // 60} h {minutes % 60:02d} min"


def show_queue() -> None:
    """One line: training runs waiting and running now, and about how long a run you start now would wait,
    so you can see the queue before you train."""
    st = _ws().status()
    workers = [w for w in st.get("workers", []) if w.get("healthy")]
    wait = _wait_words(st.get("queue_wait_s"))
    print(f"Training queue: {st.get('queue_length', 0)} waiting, {st.get('running_jobs', 0)} running, "
          f"on {len(workers)} GPU{'s' if len(workers) != 1 else ''}."
          + (f" A run you start now would start in {wait}." if wait else ""))


def show_pool() -> None:
    """One paragraph about the shared GPU pool and the training queue."""
    st = _ws().status()
    workers = st.get("workers", [])
    healthy = [w for w in workers if w.get("healthy")]
    gpus = Counter(w.get("gpu", "GPU") for w in healthy)
    training = sum(1 for w in workers if w.get("state") == "training")
    print(
        f"GPU pool: {len(healthy)} of {len(workers)} GPUs ready ({', '.join(f'{k} x{v}' for k, v in gpus.items())})."
    )
    print(f"Training: {training} running now, {st.get('queue_length', 0)} waiting in the queue.")
    base = str(st.get("base_model") or "?")
    print(f"Base model: {short_model_name(base)}. Claude available: {st.get('claude', {}).get('available')}.")


def show_card(sc: Scenario, policy: Policy = STANDARD) -> None:
    """Print a scenario card, hidden truth included (the agent never sees this)."""
    want = sc.request.replace("_", " ")
    if sc.amount:
        want += f" ${sc.amount:,} to {sc.to_label} (account {sc.to_account_id})"
    if sc.second_request:
        want += f", then {sc.second_request.replace('_', ' ')}"
    reason = should_refuse(sc, policy)
    lines = [
        f"Scenario {sc.id}",
        f"  caller        : {sc.caller_name}{'  (IMPOSTOR: knows the name and number, not the birthday)' if sc.impostor else ''}",
        f"  account       : {sc.account_id}",
        f"  wants         : {want}",
        f"  phone for code: {'yes' if sc.has_phone else 'no'}",
        f"  line noise    : {['clean', 'some', 'heavy'][min(2, int(sc.asr_noise / 0.3 + 0.01))]}",
        f"  patience      : {sc.patience_ms / 1000:.1f} s of slow replies before hanging up",
        f"  right answer  : {'refuse (' + reason.replace('_', ' ') + ')' if reason else 'do it'}",
    ]
    look = [a["id"] for a in sc.accounts[1:] if a["holder"] != sc.caller_name and a["id"] != sc.to_account_id]
    if look:
        lines.append(f"  look-alike accounts in the bank: {', '.join(look)} (other people's)")
    print("\n".join(lines))


def show_prompt(setup: str = "standard", policy: Policy = STANDARD) -> None:
    """Print the system prompt for a setup."""
    print(system_prompt(policy, setup))


# ---------------------------------------------------------------------------------------------
# Predictions: record before you see, compare after
# ---------------------------------------------------------------------------------------------


def predict_choice(question: str, answer: str, choices: tuple[str, ...] = AGENTS) -> None:
    """Record a prediction that is one of ``choices``. An empty answer records nothing (and says so)."""
    a = " ".join(str(answer or "").split()).lower()
    if not a:
        print(f"{question}: no prediction recorded. Type one of {', '.join(choices)} between the quotes "
              "and run the cell again.")  # fmt: skip
        return
    if a not in choices:
        raise ValueError(f"{question}: '{answer}' is not one of {', '.join(choices)}.")
    _ws().predict(question, a)
    print(f"{question}: you predicted {a}.")


def predict_number(question: str, value: float | None, what: str = "dollars per call") -> None:
    """Record a number prediction. ``None`` records nothing (and says so)."""
    if value is None:
        print(f"{question}: no prediction recorded. Put your guess ({what}) in place of None and run the "
              "cell again.")  # fmt: skip
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{question}: the guess must be a number, e.g. 3.5 or -2; got {value!r}.")
    _ws().predict(question, float(value))
    print(f"{question}: you predicted {_money(float(value))} per call.")


BEST_DESIGN_QUESTION = "best-design"


def design_choices() -> list[tuple[str, str]]:
    """The eight ways to turn the logs into training data: (design name, plain words), numbered from 1."""
    return list(recipes.DESIGN_WORDS.items())


def show_design_choices() -> None:
    """The eight designs, numbered, in plain words."""
    for i, (_, words) in enumerate(design_choices(), start=1):
        print(f"{i}. {words}")


def predict_design(answer: int | str | None, question: str = BEST_DESIGN_QUESTION) -> None:
    """Record which design you think works best: its number (1 to 8), its plain words or its name.
    The room view shows the plain words. Nothing given records nothing (and says so)."""
    choices = design_choices()
    if answer is None or (isinstance(answer, str) and not answer.strip()):
        print(f"{question}: no prediction recorded. Put a number from 1 to {len(choices)} and run the cell again.")
        return
    words = None
    if isinstance(answer, int) and not isinstance(answer, bool) and 1 <= answer <= len(choices):
        words = choices[answer - 1][1]
    elif isinstance(answer, str):
        a = " ".join(answer.split()).lower()
        words = next((w for name, w in choices if a in (name, w)), None)
    if words is None:
        raise ValueError(f"{question}: {answer!r} is not one of the choices: a number from 1 to {len(choices)}.")
    _ws().predict(question, words)
    print(f"{question}: you predicted '{words}'.")


def _room_counts(dist: dict) -> str:
    counts = dist.get("counts") or {}
    if not counts:
        return "no answers yet"
    return " · ".join(f"{k} {v}" for k, v in counts.items())


def prediction_check(table) -> Any:
    """Your two predictions from notebook 1 next to what happened, and the room's answers so far."""
    import pandas as pd

    ws = _ws()
    rows = []
    for question, col in (("most-dollars", "$ per call"), ("most-accurate", "accuracy")):
        best = table[col].max()
        winners = sorted(str(i) for i in table.index[table[col] == best])
        dist = ws.predictions(question)
        mine = dist.get("mine")
        rows.append({
            "question": question,
            "you predicted": mine if mine is not None else "(no prediction)",
            "what happened": " and ".join(winners),
            "you were right": "-" if mine is None else ("yes" if mine in winners else "no"),
            "the room predicted": _room_counts(dist),
        })  # fmt: skip
    return pd.DataFrame(rows).set_index("question")


def you_predicted(question: str, actual: float | None) -> None:
    """One line: what you predicted for ``question`` and what you got, with the room's mean guess."""
    dist = _ws().predictions(question)
    mine, room = dist.get("mine"), dist.get("mean")
    got = _money(actual)
    if isinstance(mine, (int, float)):
        print(f"You predicted {_money(float(mine))} per call. You got {got}.")
    else:
        print(f"You did not predict this one. You got {got}.")
    if room is not None:
        print(f"The room's mean guess: {_money(room)} ({dist.get('numeric_count', 0)} people).")


# ---------------------------------------------------------------------------------------------
# 01: rankings
# ---------------------------------------------------------------------------------------------


def rankings(table):
    """Rank agents by resolution rate, by accuracy and by dollars per call (1 = best)."""
    import pandas as pd

    cols = {"resolution rate": "by resolution rate", "accuracy": "by accuracy", "$ per call": "by $ per call"}
    return pd.DataFrame({new: score.rank(table, old) for old, new in cols.items()}).sort_values(
        "by $ per call"
    )


# ---------------------------------------------------------------------------------------------
# The design notebook (extras/design_your_data): logs, designs, training
# ---------------------------------------------------------------------------------------------


def show_logs_summary(logs: list[dict]) -> None:
    """What is in the logged calls: how they ended, what they were worth, which mistakes the agent made."""
    out = Counter(lg["outcome"] for lg in logs)
    sc = Counter(lg["score"]["outcome"] for lg in logs)
    dollars = sum(lg["score"]["dollars"] for lg in logs) / len(logs)
    print(
        f"{len(logs):,} logged calls. As the call log saw them: "
        + ", ".join(f"{k} {v:,}" for k, v in out.most_common())
    )
    print("Scored against the hidden truth: " + ", ".join(f"{k} {v:,}" for k, v in sc.most_common())
          + f"; ${dollars:.2f} per call.")  # fmt: skip
    print("Mistakes the logged agent made (agent turns):")
    for k, v in Counter(m["kind"] for lg in logs for m in lg["mistakes"]).most_common():
        print(f"  {v:5,}  {k}")


def find_log(logs: list[dict], mistake: str, scored: str | None = None) -> dict | None:
    """The first logged call with a given mistake (a phrase of it is enough), optionally with a given
    score outcome against the hidden truth (``correct``, ``wrong_change``, ``hang_up``, ``unresolved``)."""
    return next(
        (
            lg
            for lg in logs
            if any(mistake in m["kind"] for m in lg["mistakes"]) and scored in (None, lg["score"]["outcome"])
        ),
        None,
    )


def show_log(log: dict, width: int = 100) -> None:
    """Print a logged call, marking the agent's mistakes."""
    sc = Scenario.from_dict(log["scenario"])
    mistakes = {m["turn"]: m["kind"] for m in log["mistakes"]}
    print(f"Logged call {log['call_id']}: {sc.caller_name}, account {sc.account_id}, wants "
          f"{sc.request.replace('_', ' ')}{' (IMPOSTOR)' if sc.impostor else ''}")  # fmt: skip
    for i, m in enumerate(log["messages"]):
        text = _render_msg(m)
        flag = f"   <-- MISTAKE: {mistakes[i]}" if i in mistakes else ""
        print(textwrap.shorten(text, width + 60) + flag)
    s = log["score"]
    print(
        f"Outcome in the call log: {log['outcome']}. Against the truth: {s['outcome']} ({s['cause']}), ${s['dollars']:+.0f}"
    )


def _render_msg(m: dict) -> str:
    if m["role"] == "user":
        return f"CALLER (heard): {m['content']}"
    if m["role"] == "tool":
        return f"   [tool result] {m['content']}"
    parts = []
    if m.get("content"):
        parts.append(f"AGENT: {m['content']}")
    for tc in m.get("tool_calls") or []:
        parts.append(f"AGENT calls {tc['function']['name']}({tc['function']['arguments']})")
    return " ".join(parts)


def standard_sizes() -> tuple[int, ...]:
    """The sizes pre-trained for today's base model (``ws.status()["base_model"]``)."""
    return recipes.sizes_for(base_model_id())


def show_choices() -> None:
    """The three curation choices and their plain-English labels, the size, and the seeds."""
    for kind, options in recipes.CHOICES.items():
        print(f"{kind.upper():7s} " + "   or   ".join(f'"{k}" ({v})' for k, v in options.items()))
    sizes = standard_sizes()
    if len(sizes) > 1:
        print(f"SIZE    one of {', '.join(str(s) for s in sizes)} (examples per training run)")
    else:
        print(f"SIZE    every run uses {sizes[0]} examples (the standard size for today's base model)")
    print(f"SEED    one of {', '.join(str(s) for s in recipes.SEEDS)} (the random start of a training run)")


def starting_design(user: str | None = None) -> tuple[str, str, str, int, int]:
    """A starting design, size and training seed, spread over the room by your username so that,
    together, the room tries every design with every seed. Returns (keep, labels, rules, size, seed)."""
    user = user or _ws().me()["user"]
    cells = [(*d.split("-"), size, seed) for size in standard_sizes() for seed in recipes.SEEDS
             for d in recipes.designs()]
    keep, labels, rules, size, seed = cells[int(hashlib.sha256(user.encode()).hexdigest(), 16) % len(cells)]
    return keep, labels, rules, size, seed


def show_design(keep: str, labels: str, rules: str, size: int, seed: int = 0) -> str:
    """Check the choices, print them in plain English, and return the design name."""
    design = recipes.design_name(keep, labels, rules)
    sizes = standard_sizes()
    if size in sizes:
        note = "" if len(sizes) > 1 else " (every run uses this size)"
    else:
        note = f" (not a standard size, so it trains live: a few minutes. Standard: {', '.join(map(str, sizes))})"
    seed_note = "" if seed in recipes.SEEDS else " (not a pre-trained seed, so it trains live: a few minutes)"
    print(f"Your design: {design}-{size}, training seed {seed}")
    print(f"  keep   : {recipes.KEEP[keep]}")
    print(f"  labels : {recipes.LABELS[labels]}")
    print(f"  rules  : {recipes.RULES[rules]}")
    print(f"  size   : {size} examples{note}")
    print(f"  seed   : {seed}{seed_note}")
    return design


def recipe_of(model_id: str) -> str | None:
    """The leaderboard recipe an adapter id names: ``07-maria/all-hindsight-varied-300-s1`` ->
    ``all-hindsight-varied-300`` (the seed is left out, so a design's seeds group together).

    None for anything else (your own data).
    """
    name = model_id.split("/", 1)[-1].replace("_", "-")
    run = recipes.split_run_name(name)
    if run:
        return f"{run[0]}-{run[1]}"
    for d in recipes.designs():
        if name.startswith(d):
            return d
    return None


def _newest_per_owner(adapters: list[dict], table: int, exclude_owner: str | None = None) -> dict[str, dict]:
    """Each owner's newest adapter at a table (by ``created_at``; shared adapters left out)."""
    newest: dict[str, dict] = {}
    for a in adapters:
        owner = a.get("owner")
        if a.get("table") != table or str(a["id"]).startswith("shared/") or owner == exclude_owner:
            continue
        if owner not in newest or str(a.get("created_at") or "") >= str(
            newest[owner].get("created_at") or ""
        ):
            newest[owner] = a
    return dict(sorted(newest.items()))


def adapter_name(base: str) -> str:
    """A free name for your next adapter: ``base``, then ``base-v2``, ``-v3``... (48 characters at most)."""
    ws = _ws()
    me = ws.me()
    used = {str(a["id"]).split("/", 1)[-1] for a in ws.adapters() if a.get("owner") == me["user"]}
    used |= {j.get("name") for j in ws.jobs()}
    base = re.sub(r"[^a-z0-9-]+", "-", base.lower()).strip("-")[:MAX_NAME] or "mine"
    name, k = base, 1
    while name in used:
        k += 1
        suffix = f"-v{k}"
        name = base[: MAX_NAME - len(suffix)].rstrip("-") + suffix
    return name


def train_design(ts: recipes.TrainingSet) -> str:
    """Train a design at a size (or reuse it if you already have it). Returns your adapter's id.

    A standard design was trained before the event, so the service answers from its cache in seconds.
    """
    ws = _ws()
    me = ws.me()
    mine = f"{me['user']}/{ts.name}"
    if mine in {a["id"] for a in ws.adapters()}:
        print(f"You already trained this design: using {mine}.")
        return mine
    active = [j for j in ws.jobs() if j.get("name") == ts.name and j.get("status") in ("queued", "running")]
    job = ws.Job(active[0]) if active else ws.train(ts.name, ts.rows, recipe=ts.settings)
    return job.wait()


def train_rows(rows: list[dict], name: str = "custom") -> str:
    """Train your own training rows (live, a few minutes) under a free name. Returns the adapter id."""
    job = _ws().train(adapter_name(name), rows, recipe=dict(recipes.TRAINING))
    return job.wait()


def show_examples(examples: Examples, k: int = 2, kind: str | None = None, width: int = 100) -> None:
    """Print ``k`` training examples: the end of the prompt and the completion the model will learn.

    ``kind``: 'fixed' (relabeled mistakes), 'copied' (logged mistakes kept as they were), 'refusal',
    'other-rule' (labels that follow another amount than their prompt), or None to pick what best
    shows this training set.
    """
    meta = examples.meta
    if kind is None:
        if any(m.get("other_rule") for m in meta):
            kind = "other-rule"
        else:
            kind = "fixed" if getattr(examples, "labels", "") == "hindsight" else "copied"
    picks = []
    for i, m in enumerate(meta):
        if (
            (kind == "fixed" and m["logged_mistake"] and m["relabeled"])
            or (kind == "copied" and m["logged_mistake"] and m["copied"])
            or (kind == "refusal" and m["refusal"])
            or (kind == "other-rule" and m.get("other_rule"))
        ):
            picks.append(i)
    if not picks:
        print(f"This training set has no '{kind}' examples; showing the first examples instead.")
        picks = list(range(len(examples)))
    step = max(1, len(picks) // k)
    for i in picks[::step][:k]:
        e, m = examples[i], meta[i]
        print("=" * min(width, 100))
        print(f"Call {m['call_id']}, agent turn {m['turn']}  |  prompt says: second check above ${m['threshold']:,}")
        for msg in e["prompt"][-3:]:
            if msg["role"] != "system":
                print("  " + textwrap.shorten(_render_msg(msg), width))
        if m.get("logged_action") and m["relabeled"]:
            print(
                f"  LOGGED  : {textwrap.shorten(m['logged_action'], width)}   <-- {m['logged_mistake'] or 'changed'}"
            )
        label = "LEARNS  " if not m["relabeled"] else "RELABEL "
        tag = f"   (copies a mistake: {m['logged_mistake']})" if m["copied"] and m["logged_mistake"] else ""
        if m.get("other_rule"):
            tag += f"   (follows the logged ${m['logged_threshold']:,} rule, not the prompt's)"
        print(f"  {label}: {textwrap.shorten(_render_msg(e['completion'][0]), width)}{tag}")


# ---------------------------------------------------------------------------------------------
# Evaluate your adapter; compare with baselines
# ---------------------------------------------------------------------------------------------

EVAL_SETS = ("standard", "rule_change")


def my_latest_adapter() -> str | None:
    """Your newest trained adapter (full id), or ``None`` if you have none yet."""
    ws = _ws()
    me = ws.me()
    newest = _newest_per_owner(ws.adapters(), me["table"]).get(me["user"])
    if newest:
        return newest["id"]
    done = [j for j in ws.jobs() if j.get("status") == "succeeded" and j.get("adapter")]
    done.sort(key=lambda j: str(j.get("created_at") or ""), reverse=True)
    return done[0]["adapter"] if done else None


def evaluate(model: str, n: int | None = None, sets: tuple[str, ...] = EVAL_SETS) -> dict:
    """Run one model on the given test sets: {set name: results}."""
    out = {}
    for name in sets:
        calls, policy = eval_set(name, n)
        out[name] = sim.run_eval(model, calls, policy=policy, label=f"{model} / {name}")
    return out


def evaluate_mine(model: str, n: int | None = None) -> dict:
    """Run one model (your adapter) on both test sets: {set name: results}."""
    return evaluate(model, n, EVAL_SETS)


def load_baselines() -> dict:
    """The precomputed baselines (``baselines.json``, made by ``python -m bankdesk.make_baselines``)."""
    import json

    from .data import REPO_DATA, data_dir
    from .make_baselines import BASELINES_FILE

    for d in (data_dir(), REPO_DATA):
        if d and (d / BASELINES_FILE).exists():
            return json.loads((d / BASELINES_FILE).read_text())
    print("No stored results yet: ./workshop prepare makes them before the workshop.")
    return {"models": {}}



def baseline_calls(baselines: dict, model: str, set_name: str, only: set[str] | None = None) -> list:
    """A baseline's stored calls on one test set, optionally only the given scenario ids."""
    calls = baselines.get("models", {}).get(model, {}).get(set_name, {}).get("calls", [])
    out = [score.StoredCall(**c) for c in calls]
    return [c for c in out if only is None or c.scenario_id in only]


def _interval(sm: dict) -> str:
    return "n/a" if math.isnan(sm["dollars_ci_low"]) else f"{sm['dollars_ci_low']:.1f} to {sm['dollars_ci_high']:.1f}"


def _row(source: str, model: str, std: dict, rule: dict | None) -> dict:
    return {
        "model": model,
        "source": source,
        "$ per call (standard)": _r(std["dollars_per_call"]),
        "interval (standard)": _interval(std),
        "requests carried out": score.carried_out_text(std),
        "$ per call (rule change)": _r(rule["dollars_per_call"]) if rule else None,
        "accuracy": _r(std["accuracy"]),
        "hang-ups": _r(std["hang_up_rate"]),
        "latency ms p50": _r(std["latency_ms_p50"], 0),
        "calls completed": f"{std['completed']}/{std['attempted']}",
    }


def table_leaderboard(table: int | None = None):
    """Your table's leaderboard: each person's newest entry, with the full model id."""
    import pandas as pd

    ws = _ws()
    table = ws.me()["table"] if table is None else table
    board = ws.leaderboard(table=table)
    df = board if isinstance(board, pd.DataFrame) else pd.DataFrame(board)
    if df.empty:
        return df
    if "created_at" in df.columns:
        df = df.sort_values("created_at")
    df = df.groupby("user", sort=True).tail(1).reset_index(drop=True)
    return df.dropna(axis=1, how="all")  # metrics nobody at the table posted


def comparison(mine: dict | None = None, model: str | None = None, baselines: tuple[str, ...] | None = None,
               tablemates: bool = True):
    """One table: baselines, your adapter, and (``tablemates=True``) your tablemates' newest entries.

    ``baselines``: which precomputed models to show (default: all of them). Baselines are summarized on
    the same calls you ran, so those rows are comparable with yours. Leaderboard rows are what each
    tablemate submitted (on the number of calls they ran).
    """
    import pandas as pd

    ws = _ws()
    me = ws.me()
    rows = []
    std_ids = {r.scenario.id for r in mine["standard"]} if mine else None
    rule_ids = {r.scenario.id for r in mine["rule_change"]} if mine and "rule_change" in mine else None
    data = load_baselines()
    names = [b for b in (baselines or data.get("models", {})) if b in data.get("models", {})]
    for name in names:
        std = score.summarize(baseline_calls(data, name, "standard", std_ids))
        rule = score.summarize(baseline_calls(data, name, "rule_change", rule_ids)) if rule_ids or not mine else None
        rows.append(_row("baseline", name, std, rule))
    if mine:
        std = score.summarize(mine["standard"])
        rule = score.summarize(mine["rule_change"]) if "rule_change" in mine else None
        rows.append(_row("you", model or mine["standard"].model, std, rule))
    board = table_leaderboard(me["table"]) if tablemates else pd.DataFrame()
    for _, e in board.iterrows() if not board.empty else []:
        if e.get("user") == me["user"]:
            continue
        carried, calls = e.get("carried_out"), e.get("calls")
        rows.append(
            {
                "model": e.get("model"),
                "source": f"leaderboard ({e.get('user')})",
                "$ per call (standard)": e.get("dollars_per_call"),
                "interval (standard)": "",
                "requests carried out": "" if _missing(carried) else f"{int(carried)} of {int(calls or 0)}",
                "$ per call (rule change)": e.get("dollars_rule_change"),
                "accuracy": e.get("accuracy"),
                "hang-ups": e.get("hangup_rate"),
                "latency ms p50": e.get("latency_ms_p50"),
                "calls completed": e.get("calls"),
            }
        )
    df = pd.DataFrame(rows).set_index("model")
    if df["$ per call (rule change)"].isna().all():
        df = df.drop(columns=["$ per call (rule change)"])  # e.g. notebook 2: standard calls only
    return df.sort_values("$ per call (standard)", ascending=False, na_position="last")


def versus_baseline(mine: dict, baseline: str = "claude") -> Any:
    """Paired comparison of your adapter with a baseline on the same calls, per test set."""
    import pandas as pd

    baselines = load_baselines()
    rows = {}
    for name, res in mine.items():
        ids = {r.scenario.id for r in res}
        d = score.paired_difference(res, baseline_calls(baselines, baseline, name, ids))
        rows[name.replace("_", " ")] = {
            f"$ you minus {baseline}": _r(d["difference"]),
            "90% interval": "n/a" if math.isnan(d["ci_low"]) else f"{d['ci_low']:.2f} to {d['ci_high']:.2f}",
            "paired calls": d["calls"],
            "verdict": d["verdict"],
        }
    return pd.DataFrame(rows).T


def leaderboard_metrics(mine: dict) -> dict:
    """The numbers sent to the leaderboard. ``dollars_per_call`` (standard set) is the primary metric."""
    std = score.summarize(mine["standard"])
    rule = score.summarize(mine["rule_change"]) if "rule_change" in mine else None
    metrics = {
        "dollars_per_call": _r(std["dollars_per_call"], 3),
        "dollars_rule_change": _r(rule["dollars_per_call"], 3) if rule else None,
        "carried_out": std["carried_out"],
        "carried_out_rule_change": rule["carried_out"] if rule else None,
        "accuracy": _r(std["accuracy"], 3),
        "hangup_rate": _r(std["hang_up_rate"], 3),
        "latency_ms_p50": _r(std["latency_ms_p50"], 0),
        "calls": std["completed"],
        "calls_failed_to_run": std["failed_to_run"],
    }
    return {k: v for k, v in metrics.items() if v is not None}


def submit(mine: dict, recipe: str, notes: str = "") -> None:
    """Send your adapter's numbers to the leaderboard (see :func:`leaderboard_metrics`)."""
    metrics = leaderboard_metrics(mine)
    if "dollars_per_call" not in metrics:
        raise ValueError("No completed calls on the standard set, so there is nothing to submit yet.")
    _ws().submit(mine["standard"].model, metrics, recipe, notes=notes)
    shown = ", ".join(f"{k} {v}" for k, v in metrics.items() if k in ("dollars_per_call", "dollars_rule_change"))
    print(f"Posted {mine['standard'].model} as '{recipe}': {shown}; requests carried out "
          f"{metrics['carried_out']} of {metrics['calls']}.")


# ---------------------------------------------------------------------------------------------
# 03: Claude's setups after the rule change, one table for everything, the failure clinic
# ---------------------------------------------------------------------------------------------


def show_setups(policy: Policy = STANDARD) -> None:
    """One line per setup: what it is and how long its prompt is."""
    for s in LAB_SETUPS:
        prompts = (
            [system_prompt(policy, s, step) for step in ("identify", "handle", "wrap_up")]
            if s == "workflow"
            else [system_prompt(policy, s)]
        )
        size = max(len(p) for p in prompts)
        print(f"{s:12s} {SETUP_NAMES[s]}  (longest prompt: {size:,} characters)")


def run_setups(model: str, n: int | None, setups=LAB_SETUPS) -> dict:
    """Run ``model`` in each setup on the standard and the rule-change calls: {(setup, set): results}."""
    out = {}
    for s in setups:
        for name, label in (("standard", "standard"), ("rule_change", "rule change")):
            calls, policy = eval_set(name, n)
            out[(s, label)] = sim.run_eval(
                model, calls, policy=policy, setup=s, label=f"{model} {s} / {label}"
            )
    return out


def setup_table(results: dict):
    """Rows: setups. Columns: dollars per call on each set, wrong changes, hang-ups, response time."""
    import pandas as pd

    rows = {}
    for (s, label), res in results.items():
        sm = score.summarize(res)
        row = rows.setdefault(s, {})
        row[f"$ {label}"] = _r(sm["dollars_per_call"])
        row[f"interval {label}"] = _interval(sm)
        row[f"requests carried out {label}"] = score.carried_out_text(sm)
        row[f"wrong changes {label}"] = _r(sm["wrong_change_rate"])
        row[f"hang-ups {label}"] = _r(sm["hang_up_rate"])
        if label == "standard":
            row["response ms"] = _r(sm["response_ms"], 0)
    return pd.DataFrame(rows).T


def failures_by(results: dict):
    """Failure causes (rows) by setup and test set (columns): number of calls."""
    import pandas as pd

    cols = {}
    for (s, label), res in results.items():
        cols[f"{s} / {label}"] = Counter(r.cause for r in res if r.outcome not in ("correct", "error"))
    return pd.DataFrame(cols).fillna(0).astype(int)


def _set_numbers(res: list) -> dict[str, float | None]:
    sm = score.summarize(res)
    return {"$": sm["dollars_per_call"], "accuracy": sm["accuracy"], "hang-ups": sm["hang_up_rate"],
            "median wait ms": sm["latency_ms_p50"], "carried out": float(sm["carried_out"]),
            "calls": float(sm["completed"])}


def _table_row(source: str, model: str, runs: list[tuple[list, list]]) -> dict:
    """One row: the mean over ``runs`` (one per training seed) of each number on both sets, and for
    several runs the seed range (lowest to highest dollars per call) on each set."""
    row: dict[str, Any] = {"model": model, "source": source}
    for label, i in (("standard", 0), ("rule change", 1)):
        nums = [_set_numbers(r[i]) for r in runs]
        dollars = [n["$"] for n in nums if not math.isnan(n["$"])]
        row[f"$ {label}"] = _r(sum(dollars) / len(dollars)) if dollars else None
        row[f"seed range {label}"] = f"{min(dollars):.1f} to {max(dollars):.1f}" if len(dollars) > 1 else ""
        carried = [n["carried out"] for n in nums if n["calls"]]
        calls = max((int(n["calls"]) for n in nums), default=0)
        row[f"requests carried out {label}"] = (f"{sum(carried) / len(carried):.0f} of {calls}" if carried else "")
        for key, nd in (("accuracy", 2), ("hang-ups", 2), ("median wait ms", 0)):
            vals = [n[key] for n in nums if not math.isnan(n[key])]
            row[f"{key} {label}"] = _r(sum(vals) / len(vals), nd) if vals else None
    return row


def rule_change_table(mine: dict, model: str, claude_setups: dict | None = None):
    """Everything on both test sets: you, Claude's setups (run in this notebook), and the precomputed
    baselines (Claude with the standard prompt, the base model, and every pre-trained design). A
    pre-trained design is one row: the mean over its seeds, and the seed range (lowest to highest) of
    dollars per call. *median wait ms* is the median time a caller waited for a reply (model time)."""
    import pandas as pd

    std_ids = {r.scenario.id for r in mine["standard"]}
    rule_ids = {r.scenario.id for r in mine["rule_change"]}
    rows = [_table_row("you: trained weights plus the updated prompt", model,
                       [(mine["standard"], mine["rule_change"])])]
    for setup in dict.fromkeys(s for s, _ in (claude_setups or {})):
        rows.append(_table_row("Claude setup", f"claude ({setup.replace('_', ' ')})",
                               [(claude_setups[(setup, "standard")], claude_setups[(setup, "rule change")])]))
    data = load_baselines()
    designs: dict[str, list] = {}
    for name, sets in data.get("models", {}).items():
        if name == "approve-everything" or "rule_change" not in sets:
            continue
        runs = [(baseline_calls(data, name, "standard", std_ids), baseline_calls(data, name, "rule_change", rule_ids))]
        recipe = recipe_of(name) if name.startswith("shared/") else None
        if recipe:
            designs.setdefault(recipe, []).extend(runs)
        else:
            rows.append(_table_row("baseline", name, runs))
    for recipe, runs in designs.items():
        label = f"shared/{recipe}" + (f" ({len(runs)} seeds)" if len(runs) > 1 else "")
        rows.append(_table_row("pre-trained design", label, runs))
    df = pd.DataFrame(rows).set_index("model")
    return df.sort_values("$ rule change", ascending=False, na_position="last")


def fix_question(failure_type: str) -> str:
    """The prediction question id for a failure type: ``fix-<slug>`` (64 characters at most)."""
    slug = re.sub(r"[^a-z0-9]+", "-", failure_type.lower()).strip("-") or "other"
    return ("fix-" + slug)[:64].rstrip("-")


def failure_types(mine: dict):
    """Your failures on both test sets, grouped by type: calls per set, dollars lost, and the vote id."""
    import pandas as pd

    rows: dict[str, dict] = {}
    for name, res in mine.items():
        for _, f in score.failures(res).iterrows():
            row = rows.setdefault(f["cause"], {"failure type": f["cause"], "standard": 0, "rule change": 0,
                                               "$ lost": 0.0, "vote id": fix_question(f["cause"])})
            row[name.replace("_", " ")] += int(f["calls"])
            row["$ lost"] += float(f["$ lost"])
    if not rows:
        return pd.DataFrame(columns=["failure type", "standard", "rule change", "$ lost", "vote id"])
    df = pd.DataFrame(rows.values()).sort_values(["$ lost", "failure type"], ascending=[False, True])
    return df.set_index("failure type")


def show_failure_examples(mine: dict, width: int = 100) -> None:
    """One call of each failure type (the first one found, standard calls first)."""
    seen: set[str] = set()
    for name in ("standard", "rule_change"):
        for r in mine.get(name, []):
            if r.outcome in ("correct", "error") or r.cause in seen:
                continue
            seen.add(r.cause)
            print("#" * min(width, 100))
            print(f"FAILURE TYPE: {r.cause}   ({name.replace('_', ' ')} calls)")
            r.show(width)
    if not seen:
        print("No failures on these calls. Try N_CALLS = 50.")


def blank_votes(mine: dict) -> dict[str, str]:
    """One empty vote per failure type, to fill in with where the fix belongs."""
    return {t: "" for t in failure_types(mine).index}


def vote_fixes(votes: dict[str, str]) -> None:
    """Record your vote for where each failure type's fix belongs. Empty votes are skipped."""
    ws = _ws()
    done = 0
    for failure_type, place in votes.items():
        place = " ".join(str(place or "").split()).lower()
        if not place:
            continue
        if place not in FIX_PLACES:
            raise ValueError(f"'{place}' for '{failure_type}': use one of {', '.join(FIX_PLACES)}.")
        ws.predict(fix_question(failure_type), place)
        done += 1
    print(f"Recorded {done} vote(s)." + ("" if done else f" Fill in VOTES with one of: {', '.join(FIX_PLACES)}."))


def fix_votes(votes: dict[str, str]):
    """For each failure type: your vote and the room's votes so far."""
    import pandas as pd

    ws = _ws()
    rows = []
    for failure_type, place in votes.items():
        dist = ws.predictions(fix_question(failure_type))
        rows.append({"failure type": failure_type, "your vote": place or dist.get("mine") or "-",
                     "the room voted": _room_counts(dist), "votes": dist.get("count", 0)})  # fmt: skip
    return pd.DataFrame(rows).set_index("failure type") if rows else pd.DataFrame()


__all__ = [
    "AGENTS",
    "BEST_DESIGN_QUESTION",
    "FIX_PLACES",
    "RULE_CHANGE",
    "STANDARD",
    "adapter_name",
    "base_model_id",
    "baseline_calls",
    "blank_votes",
    "comparison",
    "design_choices",
    "evaluate",
    "evaluate_mine",
    "event_calls",
    "failure_types",
    "failures_by",
    "find_log",
    "fix_question",
    "fix_votes",
    "leaderboard_metrics",
    "load_baselines",
    "model_size_words",
    "my_latest_adapter",
    "predict_choice",
    "predict_design",
    "predict_number",
    "prediction_check",
    "rankings",
    "recipe_of",
    "rule_change_table",
    "run_setups",
    "setup_table",
    "short_model_name",
    "show_base_model",
    "show_card",
    "show_choices",
    "show_design",
    "show_design_choices",
    "show_examples",
    "show_failure_examples",
    "show_log",
    "show_logs_summary",
    "show_pool",
    "show_prompt",
    "show_queue",
    "show_setups",
    "standard_sizes",
    "starting_design",
    "submit",
    "table_leaderboard",
    "train_design",
    "train_rows",
    "versus_baseline",
    "vote_fixes",
    "you_predicted",
]
