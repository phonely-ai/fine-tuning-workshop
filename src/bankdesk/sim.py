"""Run simulated calls: a scripted caller talks to a model through OpenAI tool calling.

``run_call`` plays one scenario: the caller speaks (through the speech-recognition noise layer),
the model answers or calls tools, the bank executes the tools, and at the end the scorer compares the
account changes with the hidden truth. ``run_eval`` runs many calls in parallel.

The model is reached through a ``chat`` callable with the signature of ``workshop.chat``:
``chat(model, messages, tools=None, **kwargs) -> OpenAI chat completion as a dict``. The default is
``workshop.chat``; tests pass a fake. A few agents run locally without any server (see
:data:`LOCAL_AGENTS`).
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from . import score as scoring
from .bank import Bank
from .caller import Caller
from .policy import CHANGE_TOOLS, SETUPS, STANDARD, Policy, system_prompt, tools_for
from .scenarios import Scenario

ChatFn = Callable[..., dict]

MAX_TOOL_ROUNDS = 5
MAX_TOKENS = 400
PROGRESS_EVERY_S = 2.0

# Agents that run inside the notebook (no GPU, no API): scripted baselines.
LOCAL_AGENTS = ("approve-everything", "logged-agent", "oracle")


def default_chat() -> ChatFn:
    """``workshop.chat`` (imported lazily so bankdesk works without the SDK)."""
    import workshop

    return workshop.chat


def resolve_chat(model: str, chat: ChatFn | None) -> ChatFn:
    """Pick the chat function: local scripted agents run in-process, everything else via ``chat``."""
    if model in LOCAL_AGENTS:
        from . import mock_policy

        return mock_policy.chat
    return chat or default_chat()


@dataclass
class CallResult:
    """Everything about one simulated call."""

    model: str
    setup: str
    scenario: Scenario
    policy: Policy
    messages: list[dict] = field(default_factory=list)
    transcript: list[dict] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)
    changes: list[dict] = field(default_factory=list)
    final_db: dict = field(default_factory=dict)
    outcome: str = "unresolved"
    dollars: float = 0.0
    cause: str = ""
    hung_up: bool = False
    hangup_reason: str | None = None
    ended_by: str = ""
    caller_turns: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    waits_ms: list[float] = field(default_factory=list)
    mistakes: list[dict] = field(default_factory=list)
    error: str | None = None

    @property
    def latency_ms(self) -> float | None:
        """Mean time the caller waited for each agent reply (all model calls in between)."""
        return sum(self.waits_ms) / len(self.waits_ms) if self.waits_ms else None

    def show(self, width: int = 100, cause: bool = True, title: str | None = None) -> None:
        """Print the call as a readable transcript (what was said, what the recognizer heard, tools).
        ``cause=False`` leaves out what went wrong and ``title`` replaces the call's id (whose name says
        what kind of call it is), to let someone find what went wrong first."""
        print(self.render(width, cause, title))

    def render(self, width: int = 100, cause: bool = True, title: str | None = None) -> str:
        """The call as text."""
        import textwrap

        sc = self.scenario
        lines = [
            (
                f"{title or f'Call {sc.id}'} | agent {self.model} ({self.setup}) | second check above "
                f"${self.policy.second_check_above:,}"
            ),
            f"Truth: {sc.caller_name}, account {sc.account_id}, wants {sc.request}"
            + (f" ${sc.amount:,} to {sc.to_account_id}" if sc.amount else "")
            + (" (IMPOSTOR)" if sc.impostor else "")
            + ("" if sc.has_phone else " (cannot get the code)")
            + (f", then {sc.second_request}" if sc.second_request else ""),
            "-" * min(width, 100),
        ]
        for t in self.transcript:
            if t["speaker"] == "caller":
                lines.append(textwrap.fill(f"CALLER said : {t['said']}", width, subsequent_indent="   "))
                if t["heard"] != t["said"]:
                    lines.append(
                        textwrap.fill(f"  agent heard: {t['heard']}", width, subsequent_indent="   ")
                    )
            elif t["speaker"] == "agent":
                lines.append(textwrap.fill(f"AGENT       : {t['text']}", width, subsequent_indent="   "))
            else:
                lines.append(textwrap.shorten(f"   [tool] {t['text']}", width + 40))
        lines.append("-" * min(width, 100))
        lat = f"{self.latency_ms:.0f} ms" if self.latency_ms is not None else "n/a"
        why = f" ({self.cause})" if cause else ""
        lines.append(f"Outcome: {self.outcome}{why}, ${self.dollars:+.0f}, average wait {lat}")
        return "\n".join(lines)

    def to_log(self) -> dict:
        """A compact record for the logged-calls file (no system prompt: rebuilt from the policy)."""
        return {
            "call_id": self.scenario.id,
            "model": self.model,
            "setup": self.setup,
            "policy": self.policy.to_dict(),
            "scenario": self.scenario.to_dict(),
            "messages": self.messages[1:],
            "outcome": log_outcome(self),
            "score": {"outcome": self.outcome, "dollars": self.dollars, "cause": self.cause},
            "mistakes": self.mistakes,
        }


def log_outcome(r: CallResult) -> str:
    """How the call looks in an ordinary call log (no hidden truth): resolved, declined, hung_up, unresolved."""
    if r.hung_up and not r.changes:
        return "hung_up"
    if r.changes:
        return "resolved"
    if any(t["speaker"] == "agent" and _sounds_like_refusal(t["text"]) for t in r.transcript):
        return "declined"
    return "unresolved"


def _sounds_like_refusal(text: str) -> bool:
    from .caller import analyze_agent_text

    a = analyze_agent_text(text)
    return a.refusal


def _clean_message(msg: dict) -> tuple[dict, dict]:
    """Keep only the OpenAI fields of an assistant message; return (message, extras)."""
    out: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or None}
    if msg.get("tool_calls"):
        out["tool_calls"] = [
            {
                "id": tc.get("id") or f"call_{i}",
                "type": "function",
                "function": {
                    "name": tc["function"]["name"],
                    "arguments": tc["function"].get("arguments") or "{}",
                },
            }
            for i, tc in enumerate(msg["tool_calls"])
        ]
    extras = {k: v for k, v in msg.items() if k.startswith("mock_")}
    return out, extras


def reply_latency_ms(resp: dict, extras: dict, wall_ms: float) -> float:
    """How long the caller waited for this model reply (this drives hang-ups).

    Real models: ``resp["workshop"]["model_ms"]`` from ``ws.chat``, the model's time on a GPU of its
    own (for Claude, its live service time), so a crowded room's shared GPUs do not make callers hang
    up for reasons that have nothing to do with the model. Falls back to ``latency_ms``. Dev mode
    and tests: the scripted agent's simulated time (``mock_latency_ms``). Wall clock if none is present.
    """
    if extras.get("mock_latency_ms") is not None:
        return float(extras["mock_latency_ms"])
    ws_times = resp.get("workshop") or {}
    server = ws_times.get("model_ms")
    if server is None:
        server = ws_times.get("latency_ms")
    return float(server) if server is not None else wall_ms


def run_call(
    model: str,
    scenario: Scenario,
    policy: Policy | None = None,
    setup: str = "standard",
    chat: ChatFn | None = None,
    temperature: float = 0.0,
) -> CallResult:
    """Play one scenario against ``model`` and score it.

    Args:
        model: ``base``, ``claude``, an adapter id, or a local agent from :data:`LOCAL_AGENTS`.
        scenario: the scenario card.
        policy: business rules (default: the standard policy).
        setup: where the rules live: ``standard``, ``long_prompt``, ``workflow`` or ``code_checks``.
        chat: chat function (default ``workshop.chat``).
        temperature: sampling temperature (0 lets the API cache Claude's answers for the room).
    """
    if setup not in SETUPS:
        raise ValueError(f"unknown setup {setup!r}; choose one of {SETUPS}")
    policy = policy or STANDARD
    chat_fn = resolve_chat(model, chat)
    bank = Bank(scenario, policy, guard=(setup == "code_checks"))
    caller = Caller(scenario, policy)
    caller.code_for_caller = bank.code_for_caller
    step = "identify" if setup == "workflow" else None
    res = CallResult(model=model, setup=setup, scenario=scenario, policy=policy)
    messages: list[dict] = [{"role": "system", "content": system_prompt(policy, setup, step)}]
    first = caller.opening()
    messages.append({"role": "user", "content": first.heard})
    res.transcript.append({"speaker": "caller", "said": first.said, "heard": first.heard})
    ended = False
    try:
        while not ended:
            waited = 0.0
            spoken: list[str] = []
            for _ in range(MAX_TOOL_ROUNDS):
                if setup == "workflow":
                    messages[0] = {"role": "system", "content": system_prompt(policy, setup, step)}
                tools = tools_for(setup, step)
                t0 = time.perf_counter()
                resp = chat_fn(model, messages, tools=tools, temperature=temperature, max_tokens=MAX_TOKENS)
                wall_ms = (time.perf_counter() - t0) * 1000
                raw = resp["choices"][0]["message"]
                msg, extras = _clean_message(raw)
                lat = reply_latency_ms(resp, extras, wall_ms)
                waited += lat
                res.latencies_ms.append(lat)
                messages.append(msg)
                if extras.get("mock_mistake"):
                    res.mistakes.append({"turn": len(messages) - 2, "kind": extras["mock_mistake"]})
                if msg["content"]:
                    spoken.append(msg["content"])
                    res.transcript.append({"speaker": "agent", "text": msg["content"]})
                if not msg.get("tool_calls"):
                    break
                offered = {t["function"]["name"] for t in tools}
                for tc in msg["tool_calls"]:
                    name = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"]["arguments"] or "{}")
                        if not isinstance(args, dict):
                            raise TypeError("arguments must be a JSON object")
                    except (ValueError, TypeError) as e:
                        result: dict = {"error": f"could not parse arguments: {e}"}
                    else:
                        if name not in offered:
                            result = {"error": f"tool {name} is not available now"}
                        else:
                            result = bank.call(name, args)
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result)})
                    res.transcript.append(
                        {
                            "speaker": "tool",
                            "text": f"{name}({tc['function']['arguments']}) -> {json.dumps(result)}",
                        }
                    )
                    if name == "end_call" and name in offered:
                        ended = True
                    if setup == "workflow":
                        if name == "verify_caller" and result.get("verified"):
                            step = "handle"
                        elif name in CHANGE_TOOLS and result.get("ok") and step == "handle":
                            step = "wrap_up"
                if ended:
                    res.ended_by = "agent"
                    break
            if ended:
                break
            res.waits_ms.append(waited)
            reply = caller.respond(" ".join(spoken), waited)
            messages.append({"role": "user", "content": reply.heard})
            res.transcript.append({"speaker": "caller", "said": reply.said, "heard": reply.heard})
            if caller.ended:
                res.ended_by = "caller hung up" if caller.hung_up else "caller"
                ended = True
    except Exception as e:  # noqa: BLE001 - a failed request must not kill a whole evaluation
        res.error = f"{type(e).__name__}: {e}"
    res.messages = messages
    res.actions = bank.actions
    res.changes = bank.changes
    res.final_db = bank.final_db()
    res.hung_up = caller.hung_up
    res.hangup_reason = caller.hangup_reason
    res.caller_turns = caller.turns + 1
    s = scoring.score_call(scenario, policy, bank.changes, caller.hung_up, caller.hangup_reason)
    res.outcome, res.dollars, res.cause = s["outcome"], s["dollars"], s["cause"]
    if res.error:
        res.outcome, res.dollars, res.cause = "error", 0.0, res.error
    return res


class EvalResult(list):
    """A list of :class:`CallResult` with the model, setup and policy it was run with."""

    model: str = ""
    setup: str = "standard"
    policy: Policy = STANDARD

    def summary(self) -> dict:
        """Headline numbers (see :func:`bankdesk.score.summarize`)."""
        return scoring.summarize(self)

    def worst(self, k: int = 3) -> list[CallResult]:
        """The ``k`` most expensive calls (wrong changes first, then hang-ups)."""
        order = {"wrong_change": 0, "hang_up": 1, "unresolved": 2, "error": 3, "correct": 4}
        return sorted(self, key=lambda r: (order.get(r.outcome, 5), r.scenario.id))[:k]

    def find(self, cause_contains: str) -> list[CallResult]:
        """Calls whose failure cause contains a phrase, e.g. ``find("misheard")``."""
        return [r for r in self if cause_contains.lower() in (r.cause or "").lower()]


def run_eval(
    model: str,
    scenarios: Iterable[Scenario],
    policy: Policy | None = None,
    setup: str = "standard",
    chat: ChatFn | None = None,
    concurrency: int = 8,
    progress: bool = True,
    label: str | None = None,
) -> EvalResult:
    """Run every scenario against ``model`` in parallel and return the results in scenario order.

    Prints one updating progress line: calls done and dollars per call so far.
    """
    scs = list(scenarios)
    chat_fn = resolve_chat(model, chat)
    out = EvalResult([None] * len(scs))
    out.model, out.setup, out.policy = model, setup, policy or STANDARD
    name = label or (model if setup == "standard" else f"{model} ({setup})")
    lock = threading.Lock()
    done, failed, total = 0, 0, 0.0
    t0 = last = time.perf_counter()

    def line(final: bool = False) -> None:
        nonlocal last
        now = time.perf_counter()
        if not progress or (not final and now - last < PROGRESS_EVERY_S):
            return
        last = now
        scored = done - failed
        avg = f"${total / scored:+.2f} per call so far" if scored else "no scored calls yet"
        fails = f", {failed} failed" if failed else ""
        msg = f"\r{name}: {done}/{len(scs)} calls{fails}, {avg}, {now - t0:.0f}s"
        print(msg, end="\n" if final else "", file=sys.stdout, flush=True)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = {pool.submit(run_call, model, sc, policy, setup, chat_fn): i for i, sc in enumerate(scs)}
        for fut in as_completed(futs):
            r = fut.result()
            with lock:
                out[futs[fut]] = r
                done += 1
                failed += bool(r.error)
                total += r.dollars
                line()
    line(final=True)
    errors = [r for r in out if r.error]
    if errors and progress:
        print(
            f"  {len(errors)} of {len(out)} calls failed to run (not the model's fault) and are left out "
            f"of the scores. First error: {errors[0].error}"
        )
    return out
