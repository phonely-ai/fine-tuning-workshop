"""On-policy training data (the DAgger idea): the starting model takes calls itself, and the hindsight
labeler writes the right reply at every turn the model reached.

Logged calls hold only the conversations the logged agent got into. A model trained on them meets
conversations of its own making (a transfer where it skipped the read-back, a caller it kept asking)
and has seen no right move there. Here the starting model plays training callers, and every agent turn
it reached becomes an example whose reply is the labeler's (:func:`bankdesk.recipes.hindsight_label`:
it follows the rules in the prompt and confirms every number before acting on it, using only what the
agent could hear). A call is not cut at the first correction: the model's own later turns are what this
adds over relabeled logs.

- :func:`play` runs the calls with ``run_one(scenario, policy) -> messages`` (:func:`runner` makes one
  from :func:`bankdesk.sim.run_call`; a model served on a GPU plugs in the same way) and returns
  records shaped like logged calls, with the system prompt and the tools the model was given, so they
  can be saved and labelled again later. The labels and the examples use that same prompt and those
  tools: a rule the model was never shown cannot creep into its labels.
- :func:`label_calls` labels every turn the model reached; keeps all of them (``select="all"``) or
  only the turns where the label disagrees with the model, plus ``neighbours`` turns on each side
  (``select="disagree"``); and draws ``n`` of them at an action mix with
  :func:`bankdesk.recipes.sample_mix` (by default the mix of :func:`bankdesk.recipes.reference_mix`, as
  :func:`bankdesk.recipes.balanced_logs` does).
- :func:`onpolicy_examples` does both. :func:`onpolicy_varied_examples` varies the second-check amount
  from call to call: each call is played, prompted and labelled under its own amount.

``sample_seed`` picks which examples are drawn. The training seed (the randomness of a training run on
the same examples) is not part of the data: it goes into the training settings, so one set can be
trained with several seeds.

DAgger: Ross, Gordon and Bagnell, "A Reduction of Imitation Learning and Structured Prediction to
No-Regret Online Learning", AISTATS 2011.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

from . import mock_policy, sim
from .bank import parse_date
from .caller import analyze_agent_text
from .noise import normalize_id
from .policy import STANDARD, Policy, prompt_text, system_prompt, tools_for, without_examples
from .recipes import (
    SAMPLE_SEED,
    VARIED_THRESHOLDS,
    Examples,
    _describe_action,
    _is_refusal,
    action_category,
    hindsight_label,
    reference_mix,
    sample_mix,
    varied_pick,
)
from .scenarios import Scenario, evaluation_account_ids, should_refuse

# run_one returns the call's messages (system prompt first), or {"messages": [...], "tools": [...]}
# to say which tools the model was offered.
RunOne = Callable[[Scenario, Policy], list[dict] | dict]
PolicyFor = Callable[[Scenario], Policy]
SELECT = ("all", "disagree")
_ONE_PROMPT = ("workflow calls change their system prompt and tools at every step; on-policy labels need the "
               "prompt and tools each turn was given, so play them with switches or another setup")


# ---------------------------------------------------------------------------------------------
# Playing the calls
# ---------------------------------------------------------------------------------------------


def runner(model: str, **run_call_kwargs) -> RunOne:
    """A ``run_one`` for :func:`play`: plays a call with :func:`bankdesk.sim.run_call` and returns its
    messages and the tools the model was offered. ``model`` is any model id or local agent ``run_call``
    accepts; keyword arguments (such as ``switches``, ``setup`` or ``chat``) pass through. A call that
    failed to run raises, so :func:`play` leaves it out."""
    setup = run_call_kwargs.get("setup", "standard")
    if setup == "workflow":
        raise ValueError(_ONE_PROMPT)

    def run_one(scenario: Scenario, policy: Policy) -> dict:
        res = sim.run_call(model, scenario, policy, **run_call_kwargs)
        if res.error:
            raise RuntimeError(res.error)
        sw = run_call_kwargs.get("switches")
        tools = tools_for(setup) if sw is None or sw.tool_examples else without_examples(tools_for(setup))
        return {"messages": res.messages, "tools": tools, "caller_notes": res.caller_notes}

    return run_one


def _text(content) -> str | None:
    if isinstance(content, list):  # OpenAI content parts
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content


def plain_messages(messages: Iterable[dict]) -> list[dict]:
    """A conversation in the logged calls' format: no system prompt, only the fields training uses, and
    tool-call arguments as JSON text."""
    out = []
    for m in messages:
        role = m.get("role")
        if role == "user":
            out.append({"role": "user", "content": _text(m.get("content")) or ""})
        elif role == "tool":
            out.append({"role": "tool", "tool_call_id": m.get("tool_call_id") or "",
                        "content": _text(m.get("content")) or ""})
        elif role == "assistant":
            msg: dict = {"role": "assistant", "content": _text(m.get("content")) or None}
            calls = []
            for k, tc in enumerate(m.get("tool_calls") or []):
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                calls.append({"id": tc.get("id") or f"call_{k}", "type": "function",
                              "function": {"name": fn.get("name") or "",
                                           "arguments": args if isinstance(args, str) else json.dumps(args or {})}})
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
    return out


def _check_training_callers(scs: list[Scenario]) -> None:
    held = evaluation_account_ids()
    bad = [sc.id for sc in scs if any(a["id"] in held for a in sc.accounts)]
    if bad:
        raise ValueError(f"{len(bad)} of these callers share an account with a set models are scored on "
                         f"(first: {bad[0]}); training on them would leak the test. Use callers from "
                         "training_scenarios().")


def play(run_one: RunOne, scenarios: Iterable[Scenario], policy_for: PolicyFor | None = None,
         concurrency: int = 8) -> list[dict]:
    """Play every scenario with ``run_one`` (``concurrency`` calls at a time) and return one record per
    call, in scenario order, shaped like a logged call: ``{"call_id", "scenario", "policy", "system",
    "tools", "messages"}``. ``system`` is the system prompt the model was given and ``tools`` the tools
    it was offered (``None`` when ``run_one`` does not say); ``messages`` leave the system prompt out. A
    call that raised has an ``"error"`` and no messages. When ``run_one`` returns a dict (such as a
    logged call, :meth:`bankdesk.sim.CallResult.to_log`), its ``setup`` and ``switches`` are kept too, so
    :func:`seen_prompt` can rebuild the prompt the model saw when the dict has no system prompt, and its
    ``caller_notes`` (how each caller turn was rendered), so the calls can be said again in another
    wording (:func:`bankdesk.rerender.rerender`).

    ``policy_for(scenario)`` gives each call's rules (default: the standard policy). Callers that share
    an account with a set models are scored on are refused, since training on them would leak the test.
    """
    scs = list(scenarios)
    _check_training_callers(scs)

    def one(sc: Scenario) -> dict:
        policy = policy_for(sc) if policy_for else STANDARD
        rec: dict = {"call_id": sc.id, "scenario": sc.to_dict(), "policy": policy.to_dict(), "system": None,
                     "tools": None, "messages": []}
        try:
            out = run_one(Scenario.from_dict(sc.to_dict()), policy)
        except Exception as e:  # noqa: BLE001 - one call that fails to run must not stop the others
            rec["error"] = f"{type(e).__name__}: {e}"
            return rec
        msgs = out["messages"] if isinstance(out, dict) else out
        if msgs and msgs[0].get("role") == "system":
            rec["system"] = _text(msgs[0].get("content"))
        if isinstance(out, dict):
            for key in ("system", "tools", "setup", "switches", "caller_notes"):
                if out.get(key) is not None:
                    rec[key] = list(out[key]) if key == "tools" else out[key]
        rec["messages"] = plain_messages(msgs)
        return rec

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return list(pool.map(one, scs))


# ---------------------------------------------------------------------------------------------
# Labelling every turn the model reached
# ---------------------------------------------------------------------------------------------

_KEY_ARGS = ("account_id", "from_account_id", "to_account_id", "amount", "full_name", "date_of_birth", "day", "code")


def _norm(key: str, value) -> object:
    text = str(value if value is not None else "")
    if key.endswith("account_id"):
        return normalize_id(text)
    if key == "amount":
        try:
            return round(float(text.replace("$", "").replace(",", "").strip()))
        except ValueError:
            return text
    if key == "full_name":
        return " ".join(text.lower().split())
    if key == "date_of_birth":
        return parse_date(text) or text
    if key == "day":
        return text.strip().capitalize()
    return "".join(ch for ch in text if ch.isdigit())  # the code


def _does(msg: dict) -> tuple:
    """What a reply does, without its wording."""
    category = action_category(msg)
    calls = msg.get("tool_calls") or []
    if calls:
        fn = calls[0]["function"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError):
            args = {}
        args = args if isinstance(args, dict) else {}
        return category, fn.get("name"), tuple(sorted((k, _norm(k, v)) for k, v in args.items() if k in _KEY_ARGS))
    turn = analyze_agent_text(msg.get("content") or "")
    if category == "readback":
        return category, frozenset(turn.readback_ids), frozenset(turn.readback_amounts)
    if category == "speech":
        return category, frozenset(turn.asks), turn.anything_else
    return (category,)


def agrees(reply: dict, label: dict) -> bool:
    """True when a reply does what the label does, whatever the wording: the same tool with the same
    key arguments (account numbers, amount, name, date of birth, day, code; a card's reason is not
    compared), a read-back of the same numbers, a refusal, or speech that asks for the same details
    and offers more help alike."""
    return _does(reply) == _does(label)


def _kept(agree: list[bool], select: str, neighbours: int) -> list[bool]:
    if select == "all":
        return [True] * len(agree)
    off = [k for k, ok in enumerate(agree) if not ok]
    return [any(abs(k - j) <= neighbours for j in off) for k in range(len(agree))]


def seen_prompt(call: dict) -> tuple[str, list[dict]]:
    """The system prompt and tools a recorded call's model was given: as recorded (:func:`play` keeps
    them), or rebuilt from the call's own switches or setup and policy (a logged call keeps only those)."""
    setup = call.get("setup") or "standard"
    if setup == "workflow":
        raise ValueError(_ONE_PROMPT)
    policy = Policy.from_dict(call.get("policy"))
    system = call.get("system")
    if system is None:
        prompt = (call.get("switches") or {}).get("prompt")
        system = prompt_text(policy, prompt) if prompt else system_prompt(policy, setup)
    tools = call.get("tools")
    return system, list(tools) if tools is not None else tools_for(setup)


def label_calls(calls: Iterable[dict], select: str = "all", neighbours: int = 1, n: int | None = None,
                mix: dict[str, float] | None = None, sample_seed: int = SAMPLE_SEED,
                name: str = "on-policy") -> Examples:
    """Training examples from played calls (records from :func:`play`; logged calls work too).

    Every agent turn becomes an example: the prompt is the system prompt the model was given
    (:func:`seen_prompt`) plus the conversation up to that turn (the model's own earlier turns
    included), the tools are the ones it was offered, and the reply is the labeler's, written from that
    same prompt and those tools. ``select="disagree"`` keeps only the turns whose label disagrees with
    the model (:func:`agrees`) plus ``neighbours`` agent turns before and after each of them. With ``n``,
    :func:`bankdesk.recipes.sample_mix` draws ``n`` of the kept turns at ``mix`` (default
    :func:`bankdesk.recipes.reference_mix`) with ``sample_seed``; without it, every kept turn is
    returned. Calls that failed to run are skipped; ``.logs_info`` counts calls and turns. Saved calls
    of callers that share an account with a set models are scored on are refused, as in :func:`play`.
    """
    if select not in SELECT:
        raise ValueError(f"select must be one of {SELECT}, got {select!r}")
    if isinstance(neighbours, bool) or not isinstance(neighbours, int) or neighbours < 0:
        raise ValueError(f"neighbours must be a whole number of turns, got {neighbours!r}")
    calls = list(calls)
    _check_training_callers([Scenario.from_dict(rec["scenario"]) for rec in calls])
    items, meta = [], []
    info = {"calls": 0, "calls that failed to run": 0, "turns labelled": 0, "turns where the label differs": 0}
    for rec in calls:
        if rec.get("error"):
            info["calls that failed to run"] += 1
            continue
        info["calls"] += 1
        sc, policy = Scenario.from_dict(rec["scenario"]), Policy.from_dict(rec.get("policy"))
        msgs = plain_messages(rec["messages"])
        prompt, tools = seen_prompt(rec)
        system = {"role": "system", "content": prompt}
        turns = []
        for i, m in enumerate(msgs):
            if m["role"] != "assistant" or i == 0 or msgs[i - 1]["role"] not in ("user", "tool"):
                continue
            prefix = [system, *msgs[:i]]
            label, confirmed_first = hindsight_label(prefix, tools=tools)
            turns.append((i, m, prefix, label, confirmed_first, agrees(m, label)))
        info["turns labelled"] += len(turns)
        info["turns where the label differs"] += sum(not t[-1] for t in turns)
        keep = _kept([t[-1] for t in turns], select, neighbours)
        for (i, m, prefix, label, confirmed_first, same), kept in zip(turns, keep, strict=True):
            if not kept:
                continue
            items.append({"prompt": prefix, "completion": [label], "tools": tools})
            meta.append({
                "call_id": sc.id, "turn": i, "source": name, "kind": (sc.tags or ["?"])[0],
                "category": action_category(label), "model_category": action_category(m), "agrees": same,
                "model_action": _describe_action(m), "confirmed_first": confirmed_first, "logged_mistake": None,
                "copied": same, "relabeled": not same, "correction": not same, "refusal": _is_refusal(label),
                "call_right_answer_no": bool(should_refuse(sc, policy)), "threshold": policy.second_check_above,
                "logged_threshold": policy.second_check_above, "other_rule": False,
                "does": mock_policy.reply_kind(label),
            })
    pool = Examples(items, meta, name, info)
    pool.labels = "hindsight"
    return pool if n is None else sample_mix(pool, n, mix or reference_mix(), seed=sample_seed)


# ---------------------------------------------------------------------------------------------
# The two on-policy recipes
# ---------------------------------------------------------------------------------------------


def onpolicy_examples(run_one: RunOne, scenarios: Iterable[Scenario], policy_for: PolicyFor | None = None,
                      select: str = "all", neighbours: int = 1, n: int | None = None,
                      mix: dict[str, float] | None = None, sample_seed: int = SAMPLE_SEED,
                      concurrency: int = 8, name: str = "on-policy") -> Examples:
    """The on-policy recipe: :func:`play` the scenarios with the starting model, then
    :func:`label_calls` every turn it reached (see there for ``select``, ``neighbours``, ``n`` and
    ``mix``)."""
    calls = play(run_one, scenarios, policy_for, concurrency)
    return label_calls(calls, select, neighbours, n, mix, sample_seed, name)


def varied_policies(thresholds: tuple[int, ...] = VARIED_THRESHOLDS, rules_seed: int = 0,
                    base: Policy = STANDARD) -> PolicyFor:
    """A ``policy_for`` that gives each call one second-check amount from ``thresholds``: the same draw
    per call id as the varied designs (:func:`bankdesk.recipes.varied_pick`); the other rules stay."""
    pick = varied_pick(thresholds, rules_seed)

    def policy_for(sc: Scenario) -> Policy:
        return Policy(**{**base.to_dict(), "second_check_above": pick({"call_id": sc.id})})

    return policy_for


def onpolicy_varied_examples(run_one: RunOne, scenarios: Iterable[Scenario],
                             thresholds: tuple[int, ...] = VARIED_THRESHOLDS, rules_seed: int = 0,
                             **options) -> Examples:
    """The on-policy recipe with the second-check amount varied from call to call
    (:func:`varied_policies`): each call is played, prompted and labelled under its own amount. Takes
    the options of :func:`onpolicy_examples`; the default mix is the same as there (the standard rule's
    reference), so the two recipes stay matched."""
    options.setdefault("name", "on-policy-varied")
    return onpolicy_examples(run_one, scenarios, policy_for=varied_policies(thresholds, rules_seed), **options)


__all__ = [
    "SELECT",
    "agrees",
    "label_calls",
    "onpolicy_examples",
    "onpolicy_varied_examples",
    "plain_messages",
    "play",
    "runner",
    "seen_prompt",
    "varied_policies",
]
