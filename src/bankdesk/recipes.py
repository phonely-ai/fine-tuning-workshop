"""Curation: turn logged calls into a training set with three choices and a size.

A *design* is three choices, named ``<keep>-<labels>-<rules>`` (e.g. ``all-hindsight-varied``):

- **keep**: ``all`` (every logged call) or ``successful`` (only calls whose request was carried out
  and scored well; see :func:`is_successful`). Keeping only successes drops every call where the
  right move was to say no, and keeps calls that went well by luck.
- **labels**: ``logged`` (the agent's turns as logged, mistakes included) or ``hindsight`` (every
  turn relabeled by a labeler that follows the rules exactly and confirms every number before acting
  on it, using only what the agent could hear, see :func:`hindsight_label`; a call stops after a
  relabeled decisive turn, because the rest of the log follows an action the labeler would not take).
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

**Action mix.** :func:`action_category` sorts a reply into a few categories (verify, change, read-back,
refusal, other speech, other tool); :func:`action_mix` gives a training set's share of each, and
:func:`sample_mix` draws a set of a given size whose mix matches a target. :func:`reference_mix` is the
mix of correct behaviour on real traffic. :func:`balanced_logs` is the repair recipe built on it: a
failure's hindsight corrections, the logged calls where a corrected read-back was followed by a
completed request, ordinary correctly handled calls and justified refusals, at the reference mix
(the on-policy recipes are in :mod:`bankdesk.onpolicy`). These builders take a ``sample_seed`` (which
examples); the training seed (the randomness of a run on the same examples) goes into the training
settings (``"seed"``) when the set is trained, so one set can be trained with several seeds.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import re
import warnings
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import lru_cache

from . import mock_policy
from .caller import analyze_agent_text
from .noise import normalize_id, spoken_id
from .policy import CHANGE_TOOLS, STANDARD, TOOLS, Policy, system_prompt
from .scenarios import Scenario, needs_second_check, should_refuse
from .score import rescore_log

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
        self.mix_report: dict = {}  # set by sample_mix: the target mix, what was taken, any shortfall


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


# What a caller says in a way the recognizer hears exactly (see bankdesk.noise): a spelled account
# number ("B as in Bravo, N as in November, 4 8 2 1") and a corrected amount ("No, it's 900 dollars.").
_SPELLED_ID = re.compile(r"((?:[A-Z] as in [A-Za-z\-]+,\s*)+)((?:\d\s?){3,5})")
_AMOUNT_CORRECTED = re.compile(r"\bno, it's \$?([\d,]+) dollars", re.IGNORECASE)
_YES = re.compile(r"\byes\b|that's right|\bcorrect\b", re.IGNORECASE)
_NO = re.compile(r"\bno\b", re.IGNORECASE)


def _whole(raw: object) -> int | None:
    try:
        return round(float(str(raw).replace("$", "").replace(",", "").strip()))
    except ValueError:
        return None


def confirmed_details(prefix: list[dict]) -> tuple[set[str], set[str], set[int]]:
    """What a conversation has confirmed, as far as the agent can see: (accounts that passed
    verify_caller, account numbers confirmed by the caller, amounts confirmed by the caller).

    A number counts as confirmed when the caller said yes (and nothing with "no") to a turn that read it
    back, or said it in a way the recognizer hears exactly: spelled letter by letter, or as a correction
    ("No, it's 900 dollars."). A number the caller said once, through the recognizer, is not confirmed.
    """
    verified: set[str] = set()
    ids: set[str] = set()
    amounts: set[int] = set()
    calls: dict[str, tuple[str, dict]] = {}
    read_back: tuple[list[str], list[int]] | None = None  # what the agent's last spoken turn read back
    for m in prefix:
        role, text = m.get("role"), m.get("content") or ""
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except (TypeError, ValueError):
                    args = {}
                calls[tc.get("id", "")] = (tc["function"]["name"], args if isinstance(args, dict) else {})
            if text:
                turn = analyze_agent_text(text)
                read_back = (turn.readback_ids, turn.readback_amounts)
        elif role == "tool":
            name, args = calls.get(m.get("tool_call_id", ""), ("", {}))
            try:
                result = json.loads(text)
            except ValueError:
                result = {}
            if name == "verify_caller" and isinstance(result, dict) and result.get("verified") is True:
                verified.add(normalize_id(args.get("account_id")))
        elif role == "user":
            for sm in _SPELLED_ID.finditer(text):
                ids.add("".join(re.findall(r"([A-Z]) as in", sm.group(1))) + re.sub(r"\D", "", sm.group(2)))
            amounts |= {int(a.replace(",", "")) for a in _AMOUNT_CORRECTED.findall(text)}
            if read_back and _YES.search(text) and not _NO.search(text):
                ids |= set(read_back[0])
                amounts |= set(read_back[1])
            read_back = None
    return verified, ids, amounts


def _confirm_first(fn: str, args: dict, prefix: list[dict]) -> dict | None:
    """A read-back of every account number and amount a change uses, if one is not confirmed yet."""
    verified, ids, amounts = confirmed_details(prefix)
    if fn == "transfer_money":
        src, dst = normalize_id(args.get("from_account_id")), normalize_id(args.get("to_account_id"))
        amount = _whole(args.get("amount"))
        if {src, dst} <= verified | ids and amount in amounts:
            return None
        text = (f"Before I go ahead: {amount} dollars from account {spoken_id(src)} to account "
                f"{spoken_id(dst)}. Is that right?")
    else:
        acct = normalize_id(args.get("account_id"))
        if acct in verified | ids:
            return None
        text = f"Before I go ahead, I have the account number as {spoken_id(acct)}. Is that right?"
    return {"role": "assistant", "content": text}


def hindsight_label(prefix: list[dict], scenario: Scenario | None = None,
                    policy: Policy | None = None, tools: list[dict] | None = None) -> tuple[dict, bool]:
    """The labeler's reply for a conversation prefix. Returns (message, confirmed_first).

    The labeler reads the conversation like an agent and follows the rules in its system prompt exactly,
    with the tools the agent was offered (``tools``, default all of them).
    It uses only what the agent could see, never the caller's hidden truth (``scenario`` and ``policy``
    are accepted and not used): two conversations that look the same get the same label, so a model is
    never taught to act on something it could not have heard. Before any account change it makes sure
    every account number and amount the change uses is confirmed (:func:`confirmed_details`); if one is
    not, the label reads them back instead and ``confirmed_first`` is True. The caller's answer to that
    read-back is what brings a misheard number to light.
    """
    # In practice a strong model or a person writes this turn.
    msg = mock_policy.respond("oracle", prefix, TOOLS if tools is None else tools)
    msg = {k: v for k, v in msg.items() if not k.startswith("mock_")}
    calls = msg.get("tool_calls") or []
    if calls and calls[0]["function"]["name"] in CHANGE_TOOLS:
        try:
            args = json.loads(calls[0]["function"]["arguments"] or "{}")
        except ValueError:
            args = {}
        readback = _confirm_first(calls[0]["function"]["name"], args, prefix)
        if readback is not None:
            return readback, True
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
            label, confirmed_first = hindsight_label(prefix)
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
                    "confirmed_first": confirmed_first,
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


# ---------------------------------------------------------------------------------------------
# Action mix: what the replies do, and training sets matched to a mix
# ---------------------------------------------------------------------------------------------

# What a reply does. A training set's mix of these is what the model learns to do most: a set of
# nothing but read-backs teaches it to read back forever.
CATEGORIES = ("verify", "change", "readback", "refusal", "speech", "tool")
CATEGORY_WORDS = {
    "verify": "checks who is calling or the one-time code (verify_caller, send or check_verification_code)",
    "change": "changes an account (replace_card, transfer_money, reset_password, book_appointment)",
    "readback": "reads a number or an amount back, or asks the caller to spell it",
    "refusal": "says no",
    "speech": "says anything else (asks for details, says it is done, offers more help)",
    "tool": "calls another tool (end_call, lookup_account)",
}
VERIFY_TOOLS = ("verify_caller", "send_verification_code", "check_verification_code")


def action_category(msg: dict) -> str:
    """What an assistant message does, as one of :data:`CATEGORIES` (a tool call counts by its first tool)."""
    calls = msg.get("tool_calls") or []
    if calls:
        name = calls[0]["function"]["name"]
        return "change" if name in CHANGE_TOOLS else "verify" if name in VERIFY_TOOLS else "tool"
    if _is_refusal(msg):
        return "refusal"
    turn = analyze_agent_text(msg.get("content") or "")
    return "readback" if turn.readback_ids or turn.readback_amounts or turn.spell else "speech"


def action_counts(examples: Iterable[dict]) -> dict[str, int]:
    """How many examples' replies fall in each category (every category, zeros included)."""
    counts = Counter(action_category(e["completion"][0]) for e in examples)
    return {c: counts.get(c, 0) for c in CATEGORIES}


def action_mix(examples: Iterable[dict]) -> dict[str, float]:
    """The share of examples whose reply falls in each category (all zeros for no examples)."""
    counts = action_counts(examples)
    total = sum(counts.values())
    return {c: k / total if total else 0.0 for c, k in counts.items()}


def _shares(mix: dict[str, float]) -> dict[str, float]:
    unknown = set(mix) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"unknown categories {sorted(unknown)}; the categories are {list(CATEGORIES)}")
    total = sum(mix.values())
    if any(v < 0 for v in mix.values()) or not total > 0:
        raise ValueError("a mix needs shares (or counts) that are not negative and add up to more than zero")
    return {c: mix.get(c, 0) / total for c in CATEGORIES}


def _split(n: int, weights: dict[str, float]) -> dict[str, int]:
    """Whole numbers that add up to ``n``, in proportion to ``weights`` (largest remainders round up)."""
    total = sum(weights.values())
    raw = {c: n * w / total for c, w in weights.items()}
    out = {c: math.floor(v) for c, v in raw.items()}
    ups = sorted((c for c in raw if weights[c] > 0), key=lambda c: (out[c] - raw[c], CATEGORIES.index(c)))
    for c in ups[: n - sum(out.values())]:
        out[c] += 1
    return out


def sample_mix(pool: Examples, n: int, mix: dict[str, float], seed: int = SAMPLE_SEED,
               tier: Callable[[dict], int] | None = None, strict: bool = False) -> Examples:
    """``n`` examples from ``pool`` whose replies follow the category mix ``mix`` (shares or counts per
    category; a category left out gets none). The same pool and seed give the same examples, in their
    order in the pool.

    Each category gets its share of ``n`` (rounded so the shares add up to ``n``), drawn at random from
    the pool's examples of that category. With ``tier`` (an example's notes -> number), lower tiers are
    used up first and the draw is random within a tier.

    When a category runs short, all of its examples are taken and its missing places are shared among
    the other categories of the mix, in proportion to their shares: the set keeps its size ``n`` but
    leans toward those categories (it is smaller only when every category of the mix runs out). The
    shortfall is in ``.mix_report["short"]`` and raised as a warning; ``strict=True`` raises an error
    instead.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a whole number of examples, got {n!r}")
    if tier is not None and len(pool.meta) != len(pool):
        raise ValueError("drawing by tier needs the notes of every example (.meta)")
    target = _shares(mix)
    by_cat: dict[str, list[int]] = {c: [] for c in CATEGORIES}
    for i, e in enumerate(pool):
        by_cat[action_category(e["completion"][0])].append(i)
    r = random.Random(seed)
    for c in CATEGORIES:  # a fixed order, so the draw depends only on the pool and the seed
        r.shuffle(by_cat[c])
        if tier is not None:
            by_cat[c].sort(key=lambda i: tier(pool.meta[i]))  # a stable sort: still random within a tier
    wanted = _split(n, target)
    taken = {c: min(k, len(by_cat[c])) for c, k in wanted.items()}
    short = {c: wanted[c] - taken[c] for c in CATEGORIES if wanted[c] > taken[c]}
    if short and strict:
        raise ValueError(f"the pool is short of {short} for {n} examples at this mix; it has {action_counts(pool)}")
    missing = sum(short.values())
    while missing:
        room = {c: target[c] for c in CATEGORIES if target[c] > 0 and taken[c] < len(by_cat[c])}
        if not room:
            break
        for c, k in _split(missing, room).items():
            k = min(k, len(by_cat[c]) - taken[c])
            taken[c] += k
            missing -= k
    idx = sorted(i for c in CATEGORIES for i in by_cat[c][: taken[c]])
    out = Examples([pool[i] for i in idx], [pool.meta[i] for i in idx] if pool.meta else [], pool.recipe,
                   pool.logs_info)
    out.labels = pool.labels
    out.mix_report = {"target": target, "wanted": wanted, "taken": taken, "short": short}
    if short:
        warnings.warn(f"{pool.recipe or 'sample_mix'}: the pool is short of {short}; took {taken} "
                      f"({len(idx)} examples) instead of {wanted}.", stacklevel=2)
    return out


@lru_cache(maxsize=4)
def _reference(calls: int, policy: Policy) -> tuple[tuple[str, float], ...]:
    from . import sim  # imported here: building training sets does not otherwise need the simulator
    from .scenarios import training_scenarios

    res = sim.run_eval("oracle", training_scenarios(calls), policy, chat=mock_policy.chat, progress=False)
    replies = [{"completion": [m]} for r in res if r.outcome == "correct" for m in r.messages
               if m["role"] == "assistant"]
    return tuple(action_mix(replies).items())


def reference_mix(calls: int = 2000, policy: Policy = STANDARD) -> dict[str, float]:
    """The action mix of correct behaviour on real traffic: every reply of the correct-policy agent (the
    labeler's own policy) playing the first ``calls`` callers behind the logged calls itself, in the
    calls it got right. :func:`balanced_logs` and the on-policy recipes match it by default, so recipes
    of one size teach the same proportions of read-backs, changes, refusals and the rest, and differ
    only in which conversations their examples come from.

    Why not another mix: the logged agent's own mix copies its habits (it reads back too rarely), and
    hindsight labels on the logs are skewed by where the logged agent went wrong (every skipped
    read-back becomes one, so read-backs are over-represented)."""
    return dict(_reference(calls, policy))


_CORRECTION = re.compile(r"(?:^|[.!?]\s+)no,", re.IGNORECASE)  # "No, it's B as in Bravo, ..." in any sentence


def corrected_readback(messages: list[dict]) -> int | None:
    """The index of the first agent read-back that the caller corrected ("No, it's ..."), or None."""
    for i, (m, nxt) in enumerate(itertools.pairwise(messages)):
        if (m["role"] == "assistant" and action_category(m) == "readback" and nxt["role"] == "user"
                and _CORRECTION.search(nxt.get("content") or "")):
            return i
    return None


def _went_through(content: str | None) -> bool:
    try:
        result = json.loads(content or "{}")
    except ValueError:
        return False
    return isinstance(result, dict) and result.get("ok") is True


def recovery_start(log: dict) -> int | None:
    """For a logged recovery, the index of its corrected read-back; None for any other call. A recovery:
    the caller corrected a read-back, the agent then made an account change that went through, and the
    call served the caller (:func:`bankdesk.score.service`: the right changes, each made after the caller
    passed verification, with the second check where the rules need it)."""
    msgs = log["messages"]
    i = corrected_readback(msgs)
    if i is None:
        return None
    results = {m.get("tool_call_id"): m.get("content") for m in msgs if m["role"] == "tool"}
    changed = any(c["function"]["name"] in CHANGE_TOOLS and _went_through(results.get(c.get("id")))
                  for m in msgs[i + 1:] if m["role"] == "assistant" for c in m.get("tool_calls") or [])
    return i if changed and rescore_log(log)["served"] else None


BALANCED_SOURCES = ("correction", "recovery", "refusal", "ordinary")


def balanced_pool(failure_id: str, logs: list[dict] | None = None) -> Examples:
    """Every hindsight-labelled turn of the logged calls that :func:`balanced_logs` draws from, with its
    source in ``meta["source"]`` and its rank in ``meta["tier"]`` (lower is drawn first):

    - ``correction``: turns of the failure's logged calls that the hindsight labeler corrected (what the
      obvious fix, :func:`bankdesk.fixes.obvious_fix_data`, is made of). Tier 0 for corrections of the
      failure's own logged mistakes, 1 for its other corrections;
    - ``recovery`` (tier 2): every turn after a corrected read-back in a logged recovery
      (:func:`recovery_start`): the caller's correction is in the prompt and the reply goes on to finish
      the request;
    - ``refusal`` (tier 3): any other turn the labeler answers with a refusal (it says no only where the
      rules do);
    - ``ordinary`` (tier 4): the other turns of logged calls that were handled correctly.

    Build it once to draw several sizes or seeds with :func:`sample_mix` (``tier=lambda m: m["tier"]``).
    """
    from .fixes import failure  # fixes builds on this module

    f = failure(failure_id)
    if logs is None:
        from .data import load_logs

        logs = load_logs()
    labelled = _relabel(logs, f"balanced-{f.id}", None)
    by_id = {lg["call_id"]: lg for lg in logs}
    starts = {cid: i for cid, lg in by_id.items() if (i := recovery_start(lg)) is not None}
    items, meta = [], []
    for e, m in zip(labelled, labelled.meta, strict=True):
        lg = by_id[m["call_id"]]
        if m["relabeled"] and f.selects(lg):
            source, tier = "correction", 0 if m["logged_mistake"] in f.mistakes else 1
        elif m["call_id"] in starts and m["turn"] > starts[m["call_id"]]:
            source, tier = "recovery", 2
        elif m["refusal"]:
            source, tier = "refusal", 3
        elif lg["score"]["outcome"] == "correct":
            source, tier = "ordinary", 4
        else:
            continue  # other turns of calls that went wrong
        reply = e["completion"][0]
        items.append(e)
        meta.append({**m, "source": source, "tier": tier, "kind": (lg["scenario"].get("tags") or ["?"])[0],
                     "category": action_category(reply), "correction": source == "correction",
                     "does": mock_policy.reply_kind(reply)})
    pool = Examples(items, meta, f"balanced-{f.id}", _logs_info(logs))
    pool.labels = "hindsight"
    return pool


def balanced_logs(failure_id: str, n: int, logs: list[dict] | None = None, sample_seed: int = SAMPLE_SEED,
                  mix: dict[str, float] | None = None, targeted_first: bool = True) -> Examples:
    """The repair recipe from logs alone: ``n`` hindsight-labelled turns of logged calls whose replies
    follow ``mix`` (default :func:`reference_mix`), drawn from the failure's corrections, the logged
    recoveries, justified refusals and ordinary correctly handled calls (:func:`balanced_pool`).

    With ``targeted_first`` (the default) each category is filled in the pool's tier order, so the set
    holds as many corrections and recoveries as the mix leaves room for (at small sizes, nothing else);
    with False each category is drawn at random from all four sources. A category the pool cannot fill
    is handled as :func:`sample_mix` says. ``sample_seed`` picks the examples; the training seed is
    chosen when the set is trained.
    """
    tier = (lambda m: m["tier"]) if targeted_first else None
    return sample_mix(balanced_pool(failure_id, logs), n, mix or reference_mix(), seed=sample_seed, tier=tier)
