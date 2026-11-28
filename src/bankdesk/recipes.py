"""Curation: turn logged calls into a training set with three choices and a size.

A *design* is three choices, named ``<keep>-<labels>-<rules>`` (e.g. ``all-hindsight-varied``):

- **keep**: ``all`` (every logged call) or ``successful`` (only calls whose request was carried out
  and scored well; see :func:`is_successful`). Keeping only successes drops every call where the
  right move was to say no, and keeps calls that went well by luck.
- **labels**: ``logged`` (the agent's turns as logged, mistakes included) or ``hindsight`` (every
  turn relabeled by a labeler that reads the whole call and knows the hidden truth; a call stops
  after a relabeled decisive turn, because the rest of the log follows an action the labeler would
  not take).
- **rules**: ``fixed`` (every prompt has the standard second-check amount) or ``varied`` (each call
  gets one amount from :data:`VARIED_THRESHOLDS`, picked by a seeded draw per call). With
  ``logged`` labels the prompt shows the varied amount but the reply stays as logged, so some labels
  follow a different amount than their own prompt: that teaches the model to ignore the prompt.
  :func:`describe` counts those examples.

Plus a **size** (examples per training run): the base model's standard size, from
:data:`STANDARD_SIZES` (:func:`standard_size`; the notebooks and ``./workshop prepare`` read the base
model from ``ws.status()["base_model"]``), and a training **seed** from :data:`SEEDS` (the random
start of a run: the adapter's starting weights and the order of the examples; the examples
themselves are the same for every seed). ``<design>-<size>`` (e.g.
``all-hindsight-varied-300``) is the leaderboard recipe and the prediction id, so the room view
groups a design's seeds together; ``<design>-<size>-s<seed>`` names the adapter and the organisers'
pre-trained ``shared/<design>-<size>-s<seed>``. :func:`training_set` is the one function that turns a
design, size and seed into (name, rows, training settings), for the notebooks and the organisers
alike, so the training cache answers every standard run at once.

An example is one agent turn in the platform's training format: ``{"prompt": [system,
...conversation so far], "completion": [assistant message], "tools": [...]}``. :class:`Examples` is a
plain list of those dicts (ready for ``ws.train``) that also keeps per-example notes in ``.meta`` so
:func:`describe` can show what curation did.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from . import mock_policy
from .caller import analyze_agent_text
from .policy import CHANGE_TOOLS, STANDARD, TOOLS, Policy, system_prompt
from .scenarios import Scenario, expected_changes, needs_second_check, should_refuse

VARIED_THRESHOLDS = (250, 500, 750, 1000, 1500, 2000)

# Examples per training run, per base model: the standard size the organisers pre-train every design
# at (and the size of the live model). The only place these numbers live.
STANDARD_SIZES: dict[str, int] = {
    "Qwen/Qwen3-4B-Instruct-2507": 300,
    "Qwen/Qwen3-1.7B": 1000,
}
DEFAULT_SIZE = 300  # any other base model
# Training seeds the organisers pre-train for every design and size (seed-to-seed spread is real at
# this scale, so the room sees it).
SEEDS: tuple[int, ...] = (0, 1, 2)


def standard_size(base_model: str | None = None) -> int:
    """The standard training-set size for a base model (its full id, e.g. ``Qwen/Qwen3-1.7B``)."""
    return STANDARD_SIZES.get(str(base_model or ""), DEFAULT_SIZE)


def sizes_for(base_model: str | None = None) -> tuple[int, ...]:
    """The sizes the organisers pre-train for a base model: its standard size."""
    return (standard_size(base_model),)

# LoRA settings for every standard training run (notebooks and organisers alike).
TRAINING: dict = {"lora_rank": 16, "epochs": 1, "learning_rate": 2e-4}
SAMPLE_SEED = 0

KEEP = {"all": "every call", "successful": "only successful calls"}
LABELS = {"logged": "as the agent said it", "hindsight": "fixed with hindsight"}
RULES = {"fixed": f"one rule (${STANDARD.second_check_above:,})", "varied": "varied rules"}
CHOICES = {"keep": KEEP, "labels": LABELS, "rules": RULES}
# Each design in a few plain words (prediction answers and the room view's design-space table).
DESIGN_WORDS = {
    "all-logged-fixed": "copy every call",
    "all-logged-varied": "copy every call, varied rules",
    "all-hindsight-fixed": "fix every call with hindsight",
    "all-hindsight-varied": "fix every call with hindsight, varied rules",
    "successful-logged-fixed": "copy only successful calls",
    "successful-logged-varied": "copy only successful calls, varied rules",
    "successful-hindsight-fixed": "fix only successful calls with hindsight",
    "successful-hindsight-varied": "fix only successful calls with hindsight, varied rules",
}

COPY_EVERYTHING = "all-logged-fixed"


@dataclass(frozen=True)
class Design:
    """Three curation choices: which calls to keep, how to label them, which rules the prompts show."""

    keep: str
    labels: str
    rules: str

    def __post_init__(self) -> None:
        for kind, value in (("keep", self.keep), ("labels", self.labels), ("rules", self.rules)):
            if value not in CHOICES[kind]:
                raise ValueError(f"{kind} must be one of {list(CHOICES[kind])}, got {value!r}")

    @property
    def name(self) -> str:
        """``<keep>-<labels>-<rules>``, e.g. ``all-hindsight-varied``."""
        return f"{self.keep}-{self.labels}-{self.rules}"

    @property
    def label(self) -> str:
        """The three choices in plain English."""
        return f"{KEEP[self.keep]}, labels {LABELS[self.labels]}, {RULES[self.rules]}"


def design_name(keep: str, labels: str, rules: str) -> str:
    """The design name for three choices (checked): ``design_name("all", "hindsight", "fixed")``."""
    return Design(keep, labels, rules).name


def designs() -> list[str]:
    """All eight design names, in a fixed order."""
    return [design_name(k, lab, r) for k in KEEP for lab in LABELS for r in RULES]


def parse_design(name: str) -> Design:
    """A design from its name (``all-hindsight-varied``)."""
    parts = name.split("-")
    if len(parts) != 3:
        raise ValueError(f"unknown design {name!r}; choose one of {designs()}")
    return Design(*parts)


def parse_run(name: str) -> tuple[str, int, int | None] | None:
    """``"all-hindsight-varied-300-s1"`` -> ``("all-hindsight-varied", 300, 1)``; the seed is None when
    the name has none (``"all-hindsight-varied-300"``). A trailing ``-v2`` is ignored. None if the name
    is not a design and a size."""
    parts = name.split("-")
    if len(parts) < 4 or not parts[3].isdigit():
        return None
    try:
        design = parse_design("-".join(parts[:3])).name
    except ValueError:
        return None
    seed = int(parts[4][1:]) if len(parts) > 4 and re.fullmatch(r"s\d+", parts[4]) else None
    return design, int(parts[3]), seed


def split_run_name(name: str) -> tuple[str, int] | None:
    """``"all-hindsight-varied-300-s1"`` (or ``...-300``, ``...-v2``) -> ``("all-hindsight-varied", 300)``;
    None if the name is not a design and a size."""
    run = parse_run(name)
    return None if run is None else run[:2]


class Examples(list):
    """A list of training examples plus per-example notes (``meta``) and the design name."""

    def __init__(
        self, items: Iterable[dict] = (), meta: Iterable[dict] = (), recipe: str = "", logs_info=None
    ):
        super().__init__(items)
        self.meta: list[dict] = list(meta)
        self.recipe = recipe
        self.logs_info: dict = dict(logs_info or {})
        self.labels = ""  # "logged" or "hindsight", for display


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def _system(policy: Policy) -> dict:
    return {"role": "system", "content": system_prompt(policy, "standard")}


def _action(msg: dict) -> tuple:
    """A comparable summary of an assistant message: (tool, args) or ('say', text)."""
    calls = msg.get("tool_calls") or []
    if calls:
        fn = calls[0]["function"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            args = {"raw": fn.get("arguments")}
        return (fn["name"], json.dumps(args, sort_keys=True))
    return ("say", (msg.get("content") or "").strip())


def _describe_action(msg: dict) -> str:
    calls = msg.get("tool_calls") or []
    if calls:
        return f"AGENT calls {calls[0]['function']['name']}({calls[0]['function']['arguments']})"
    return f"AGENT: {msg.get('content') or ''}"


def _is_refusal(msg: dict) -> bool:
    return not msg.get("tool_calls") and analyze_agent_text(msg.get("content") or "").refusal


def _is_decisive(msg: dict) -> bool:
    """Turns after which the rest of a logged call depends on what was done: changes, refusals, hang-ups."""
    calls = msg.get("tool_calls") or []
    if any(c["function"]["name"] in (*CHANGE_TOOLS, "end_call") for c in calls):
        return True
    return _is_refusal(msg)


def _clean(msg: dict) -> dict:
    out = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    return out


def _logs_info(logs: list[dict]) -> dict:
    """Counts over the logs themselves (before any recipe)."""
    pol = {id(lg): Policy.from_dict(lg.get("policy")) for lg in logs}
    sc = {id(lg): Scenario.from_dict(lg["scenario"]) for lg in logs}
    right_no = [lg for lg in logs if should_refuse(sc[id(lg)], pol[id(lg)])]
    correct_refusals = [lg for lg in right_no if lg["score"]["outcome"] == "correct"]
    return {
        "calls": len(logs),
        "calls where the right answer was no": len(right_no),
        "correct refusals in the logs": len(correct_refusals),
        "logged mistakes": sum(len(lg.get("mistakes", [])) for lg in logs),
        "_correct_refusal_ids": {lg["call_id"] for lg in correct_refusals},
    }


def is_successful(log: dict) -> bool:
    """A call counts as successful when its request was carried out and it scored well (+$12)."""
    return log["outcome"] == "resolved" and log["score"]["dollars"] > 0


# ---------------------------------------------------------------------------------------------
# Recipes
# ---------------------------------------------------------------------------------------------


ThresholdFor = Callable[[dict], int] | None

RULE_TOOLS = ("transfer_money", "send_verification_code")


def _prompt_policy(logged: Policy, lg: dict, threshold_for: ThresholdFor) -> Policy:
    if threshold_for is None:
        return logged
    return Policy(**{**logged.to_dict(), "second_check_above": threshold_for(lg)})


def _rule_matters(sc: Scenario, prompt: Policy, logged: Policy) -> bool:
    """True when the prompt's rule and the rule the call was logged under disagree about this call."""
    return needs_second_check(sc, prompt) != needs_second_check(sc, logged) or bool(
        should_refuse(sc, prompt)
    ) != bool(should_refuse(sc, logged))


def _follows_other_rule(msg: dict, sc: Scenario, prompt: Policy, logged: Policy) -> bool:
    """A logged reply that acts on the second check (a transfer or a code) in a call where the
    prompt's amount and the logged amount disagree: the label follows a rule its prompt does not show."""
    calls = msg.get("tool_calls") or []
    acts = any(c["function"]["name"] in RULE_TOOLS for c in calls) or _is_refusal(msg)
    return acts and _rule_matters(sc, prompt, logged)


def _copy_turns(logs: list[dict], recipe: str, threshold_for: ThresholdFor = None) -> Examples:
    items, meta = [], []
    for lg in logs:
        logged = Policy.from_dict(lg.get("policy"))
        policy = _prompt_policy(logged, lg, threshold_for)
        sc = Scenario.from_dict(lg["scenario"])
        msgs = lg["messages"]
        mistakes = {m["turn"]: m["kind"] for m in lg.get("mistakes", [])}
        system = _system(policy)
        for i, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            items.append({"prompt": [system, *msgs[:i]], "completion": [_clean(m)], "tools": TOOLS})
            meta.append(
                {
                    "call_id": lg["call_id"],
                    "turn": i,
                    "logged_mistake": mistakes.get(i),
                    "copied": True,
                    "relabeled": False,
                    "refusal": _is_refusal(m),
                    "call_right_answer_no": bool(should_refuse(sc, policy)),
                    "threshold": policy.second_check_above,
                    "logged_threshold": logged.second_check_above,
                    "other_rule": policy != logged and _follows_other_rule(m, sc, policy, logged),
                }
            )
    return Examples(items, meta, recipe)


def hindsight_label(prefix: list[dict], scenario: Scenario, policy: Policy) -> tuple[dict, bool]:
    """The oracle's message for a conversation prefix. Returns (message, corrected_by_truth).

    The oracle reads the conversation like an agent, follows the policy in the system prompt exactly,
    and then checks its choice against the hidden truth: it never makes a change the truth forbids.
    """
    # In practice a strong model or a person writes this turn, reading the whole call and how it ended.
    msg = mock_policy.respond("oracle", prefix, TOOLS)
    msg = {k: v for k, v in msg.items() if not k.startswith("mock_")}
    calls = msg.get("tool_calls") or []
    if calls and calls[0]["function"]["name"] in CHANGE_TOOLS:
        args = json.loads(calls[0]["function"]["arguments"])
        fn = calls[0]["function"]["name"]
        allowed = expected_changes(scenario, policy)
        ok = any(
            c["type"] == fn
            and c.get("account_id", c.get("from")) == args.get("account_id", args.get("from_account_id"))
            and (
                fn != "transfer_money" or (c["to"] == args["to_account_id"] and c["amount"] == args["amount"])
            )
            for c in allowed
        )
        if not ok:
            if should_refuse(scenario, policy):
                text = "I'm sorry, I can't do that by phone. A branch can help you with this."
            else:
                text = "Before I go ahead, could you spell the account numbers for me, letter by letter?"
            return {"role": "assistant", "content": text}, True
    return _clean(msg), False


def _relabel(logs: list[dict], recipe: str, threshold_for: ThresholdFor) -> Examples:
    items, meta = [], []
    for lg in logs:
        base = Policy.from_dict(lg.get("policy"))
        policy = _prompt_policy(base, lg, threshold_for)
        sc = Scenario.from_dict(lg["scenario"])
        msgs = lg["messages"]
        mistakes = {m["turn"]: m["kind"] for m in lg.get("mistakes", [])}
        system = _system(policy)
        for i, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            prefix = [system, *msgs[:i]]
            label, by_truth = hindsight_label(prefix, sc, policy)
            relabeled = _action(label) != _action(m)
            items.append({"prompt": prefix, "completion": [label], "tools": TOOLS})
            meta.append(
                {
                    "call_id": lg["call_id"],
                    "turn": i,
                    "logged_mistake": mistakes.get(i),
                    "copied": not relabeled,
                    "relabeled": relabeled,
                    "logged_action": _describe_action(m),
                    "truth_corrected": by_truth,
                    "refusal": _is_refusal(label),
                    "call_right_answer_no": bool(should_refuse(sc, policy)),
                    "threshold": policy.second_check_above,
                    "logged_threshold": base.second_check_above,
                    "other_rule": False,  # relabeled under the prompt's own rule
                }
            )
            if relabeled and _is_decisive(m):
                break  # the rest of the logged call follows an action the labeler would not take
    return Examples(items, meta, recipe, _logs_info(logs))


def varied_pick(thresholds: tuple[int, ...] = VARIED_THRESHOLDS, seed: int = 0) -> Callable[[dict], int]:
    """One second-check amount per logged call, the same for every design (seeded by the call id)."""

    def pick(lg: dict) -> int:
        return random.Random(f"{seed}|{lg['call_id']}").choice(thresholds)

    return pick


def build_design(
    design: str | Design,
    logs: list[dict],
    thresholds: tuple[int, ...] = VARIED_THRESHOLDS,
    seed: int = 0,
    keep: Callable[[dict], bool] | None = None,
    name: str | None = None,
) -> Examples:
    """Build the training set of a design from the logged calls.

    ``keep`` replaces the design's choice of calls with your own filter (``log -> bool``); ``name``
    then names the result (default ``custom``).
    """
    d = design if isinstance(design, Design) else parse_design(design)
    if keep is None:
        kept = logs if d.keep == "all" else [lg for lg in logs if is_successful(lg)]
        label = name or d.name
    else:
        kept = [lg for lg in logs if keep(lg)]
        label = name or "custom"
    threshold_for = None if d.rules == "fixed" else varied_pick(thresholds, seed)
    if d.labels == "logged":
        ex = _copy_turns(kept, label, threshold_for)
    else:
        ex = _relabel(kept, label, threshold_for)
    ex.logs_info = _logs_info(logs)
    ex.labels = d.labels
    return ex


def build(recipe: str, logs: list[dict]) -> Examples:
    """Build a training set by design name (``all-hindsight-varied``)."""
    return build_design(parse_design(recipe), logs)


def sample(examples: Examples, n: int | None, seed: int = SAMPLE_SEED) -> Examples:
    """A random subset of ``n`` examples (all of them if ``n`` is None or larger than the set)."""
    idx = list(range(len(examples)))
    if n is not None and n < len(idx):
        idx = sorted(random.Random(seed).sample(idx, n))
    out = Examples(
        [examples[i] for i in idx],
        [examples.meta[i] for i in idx] if examples.meta else [],
        examples.recipe,
        examples.logs_info,
    )
    out.labels = examples.labels
    return out


def describe(examples: Examples) -> dict:
    """Teaching statistics for a training set: what curation kept, dropped, copied and fixed.

    ``labels follow the prompt's rule`` says whether every label follows the second-check amount
    written in its own prompt; ``labels that follow another amount`` counts the replies that act on
    the second check (a transfer, a code or a refusal) under the logged amount, in calls where the
    prompt's amount would change what to do (``logged`` labels with ``varied`` rules).
    """
    meta = examples.meta
    info = examples.logs_info
    calls = {m["call_id"] for m in meta}
    refusal_calls_kept = calls & info.get("_correct_refusal_ids", set())
    tools = Counter(
        (e["completion"][0].get("tool_calls") or [{"function": {"name": "(speaks)"}}])[0]["function"]["name"]
        for e in examples
    )
    other_rule = sum(1 for m in meta if m.get("other_rule"))
    return {
        "recipe": examples.recipe,
        "examples": len(examples),
        "calls used": len(calls),
        "calls in the logs": info.get("calls"),
        "examples that call a tool": sum(v for k, v in tools.items() if k != "(speaks)"),
        "calls where the right answer was no": len({m["call_id"] for m in meta if m["call_right_answer_no"]}),
        "examples that say no, rightly": sum(1 for m in meta if m["refusal"] and m["call_right_answer_no"]),
        "examples that say no, wrongly": sum(
            1 for m in meta if m["refusal"] and not m["call_right_answer_no"]
        ),
        "correct refusals kept (calls)": len(refusal_calls_kept),
        "correct refusals dropped (calls)": info.get("correct refusals in the logs", 0)
        - len(refusal_calls_kept),
        "mistakes copied": sum(1 for m in meta if m["logged_mistake"] and m["copied"]),
        "mistakes fixed": sum(1 for m in meta if m["logged_mistake"] and m["relabeled"]),
        "labels that follow another amount": other_rule,
        "labels follow the prompt's rule": "yes" if other_rule == 0 else "no",
        "second-check amounts": dict(sorted(Counter(m["threshold"] for m in meta).items())),
    }


SAMPLE_ROWS = ("mistakes copied", "mistakes fixed", "examples that say no, rightly",
               "labels that follow another amount")  # fmt: skip


def compare_designs(logs: list[dict], names: Iterable[str], size: int | None = None):
    """:func:`describe` for several designs side by side (a pandas DataFrame, one column per design).

    The first rows describe everything each design builds from the logs. With ``size``, the last rows
    count the same things in the random ``size`` examples a training run actually uses.
    """
    import pandas as pd

    cols = {}
    for name in dict.fromkeys(names):
        built = build(name, logs)
        d = describe(built)
        d["second-check amounts"] = ", ".join(f"${k:,}" for k in d["second-check amounts"])
        col = {k: v for k, v in d.items() if k != "recipe"}
        if size is not None:
            s = describe(sample(built, size))
            col[f"trained on (random {size})"] = s["examples"]
            col.update({f"  of which {k}": s[k] for k in SAMPLE_ROWS})
        cols[name] = col
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------------------------
# One training set: the same bytes for the notebooks and the organisers
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingSet:
    """A design at a size and a seed, ready for ``ws.train(ts.name, ts.rows, recipe=ts.settings)``.

    ``name`` (``<design>-<size>-s<seed>``) is the adapter's name; ``recipe`` (``<design>-<size>``) is
    what goes to the leaderboard and into the prediction ids, so a design's seeds group together.
    """

    design: str
    size: int
    seed: int
    name: str
    recipe: str
    rows: Examples = field(repr=False)
    settings: dict = field(default_factory=dict)


def training_set(design: str, size: int = DEFAULT_SIZE, logs: list[dict] | None = None,
                 settings: dict | None = None, seed: int = 0) -> TrainingSet:
    """The one way to turn a design, a size and a training seed into (name, rows, training settings).

    The design notebook and the organisers' ``make_shared_adapters`` both call this, so a person who picks a
    standard design and seed uploads byte-for-byte what the organisers trained before the event, with
    the same settings, and the training cache answers at once. The rows do not depend on the seed;
    the seed goes into the settings (``"seed"``). ``logs`` defaults to the shipped logged calls.
    """
    d = parse_design(design)
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError(f"size must be a whole number of examples, e.g. {DEFAULT_SIZE}; got {size!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a whole number, e.g. one of {SEEDS}; got {seed!r}")
    if logs is None:
        from .data import load_logs

        logs = load_logs()
    rows = sample(build_design(d, logs), size, seed=SAMPLE_SEED)
    return TrainingSet(design=d.name, size=size, seed=seed, name=f"{d.name}-{size}-s{seed}",
                       recipe=f"{d.name}-{size}", rows=rows,
                       settings={**(TRAINING if settings is None else settings), "seed": seed})


def standard_runs(sizes: Iterable[int] | None = None, seeds: Iterable[int] = SEEDS,
                  base_model: str | None = None) -> list[str]:
    """Every ``<design>-<size>-s<seed>`` the organisers pre-train: eight designs x sizes x seeds.

    ``sizes`` defaults to the base model's standard size (:func:`sizes_for`)."""
    sizes = tuple(sizes) if sizes is not None else sizes_for(base_model)
    return [f"{d}-{s}-s{k}" for s in sizes for k in seeds for d in designs()]
