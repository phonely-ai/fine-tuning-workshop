"""Replay a saved call with one turn changed, let an agent finish it, and score it.

``replay(log, turn, message, model)`` rebuilds the call exactly: the same scenario card, the same
caller, the same recognition errors (they depend only on the scenario's seed, the trial and how many
times each detail has been said) and the same bank. It feeds the agent messages the log recorded
before ``turn`` and checks that the caller and the tools answer each one exactly as the log says, so
the replay is known to be faithful. At ``turn`` it puts ``message`` in place of the logged agent
message (``None``: the continuing agent writes it), lets ``model`` finish the call and scores it.

``turn`` indexes ``log["messages"]`` (no system prompt), the numbering the logged mistakes use. It must
point at an agent message, or equal the number of messages to replay the whole call as logged.

``switches`` and ``policy`` replay the same agent messages under other conditions (guards on, a rule
change, a clean transcript...). The caller and the tools may then answer differently from the log;
``result.replay["diverged_at"]`` says where they first did. In that case the replay is first checked
against the log under the call's own conditions, so a difference always comes from the new conditions
and never from the replay itself.

The caller's patience depends on how long each reply took. Logs of real models record it
(``model_ms``); for the local scripted agents it is recomputed, since their time is a function of the
conversation. Without either, logged replies count as instant (``replay["logged_times"]`` says which).
A substitute takes the time and token counts of the reply it replaces: all of them when its text is
the same, and the same prompt size with its own (estimated) length when the text is edited, so a
clock times it like any other reply. A reply that came after the caller gave up (``unheard_reply``)
is offered again when the whole call is replayed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from . import mock_policy
from .policy import Policy
from .scenarios import Scenario
from .sim import (
    LOCAL_AGENTS,
    CallResult,
    ChatFn,
    StopCall,
    Switches,
    _clean_message,
    _completion_tokens,
    _play,
    resolve_chat,
)


class ReplayMismatch(AssertionError):
    """The rebuilt call did not answer the logged agent messages the way the log says."""


@dataclass
class _Record:
    """What a replay needs from a logged call or a :class:`~bankdesk.sim.CallResult`."""

    call_id: str
    scenario: Scenario
    policy: Policy
    setup: str
    switches: Switches | None
    trial: int
    model: str
    messages: list[dict]  # without the system prompt
    model_ms: list[float] | None  # each logged reply's own time, if recorded
    usage: list[dict] | None  # each logged reply's token counts, if recorded
    unheard: dict | None = None  # a reply that came after the caller gave up
    patience: str = "budget"  # logs made before the hazard model do not say: they used the budget


def _record(x: dict | CallResult) -> _Record:
    if isinstance(x, CallResult):
        if x.error:
            raise ValueError(f"call {x.scenario.id} failed to run ({x.error}); there is nothing to replay")
        return _Record(x.scenario.id, x.scenario, x.policy, x.setup, x.switches, x.trial, x.model,
                       x.messages[1:], list(x.model_ms), list(x.usage), x.unheard_reply, x.patience)  # fmt: skip
    if not isinstance(x, dict) or "messages" not in x or "scenario" not in x:
        raise TypeError("replay takes a logged call (a dict from the logs) or a CallResult")
    sw = x.get("switches")
    return _Record(
        call_id=x.get("call_id") or x["scenario"]["id"],
        scenario=Scenario.from_dict(x["scenario"]),
        policy=Policy.from_dict(x.get("policy")),
        setup=x.get("setup") or "standard",
        switches=Switches.from_dict(sw) if sw else None,
        trial=int(x.get("trial") or 0),
        model=x["model"],
        messages=list(x["messages"]),
        model_ms=x.get("model_ms"),
        usage=x.get("usage"),
        unheard=x.get("unheard_reply"),
        patience=x.get("patience") or "budget",
    )


def _same_reply(a: dict, b: dict) -> bool:
    """Two assistant messages say and do the same (tool-call ids aside)."""

    def key(m: dict) -> tuple:
        msg, _ = _clean_message(m)
        calls = [(c["function"]["name"], c["function"]["arguments"]) for c in msg.get("tool_calls") or []]
        return msg["content"], calls

    return key(a) == key(b)


class _Script:
    """A chat function that plays the logged agent messages first, then the substitute, then ``model``."""

    def __init__(self, rec: _Record, turn: int, message: dict | None, model: str, chat: ChatFn | None,
                 stop: bool = False):  # fmt: skip
        self.rec, self.turn, self.message, self.stop = rec, turn, message, stop
        self.model, self.chat = model, chat
        self.continue_with: ChatFn | None = None
        self.agent_at = [i for i, m in enumerate(rec.messages[:turn]) if m.get("role") == "assistant"]
        self.calls = 0
        self.substituted = False
        self.problem: str | None = None
        if rec.model_ms is not None:
            self.times = "recorded"
        elif rec.model in LOCAL_AGENTS:
            self.times = "recomputed"
        else:
            self.times = "missing"

    def __call__(self, model: str, messages: list[dict], tools: list[dict] | None = None, **kwargs) -> dict:
        k, at = self.calls, len(messages) - 1  # at: index in the log of the message being written
        self.calls += 1
        if k < len(self.agent_at):
            if at != self.agent_at[k]:
                self.problem = (
                    f"replay of {self.rec.call_id} is out of step: logged agent message {self.agent_at[k]} "
                    f"would land at {at}"
                )
                raise StopCall
            return self._response(dict(self.rec.messages[at]), k, messages, tools)
        if self.stop:
            raise StopCall
        if k == len(self.agent_at) and self.message is not None:
            self.substituted = True
            msg = dict(self.message)
            ms = msg.pop("latency_ms", None)
            return self._response(msg, k, messages, tools, ms=ms, usage=self._substitute_usage(msg, k))
        if k == len(self.agent_at) and self.turn == len(self.rec.messages) and self.rec.unheard is not None:
            return self._response(dict(self.rec.unheard), k, messages, tools)  # the reply the caller missed
        if self.continue_with is None:  # chosen as run_call would: local agents run in-process
            self.continue_with = resolve_chat(self.model, self.chat)
        return self.continue_with(self.model, messages, tools=tools, **kwargs)

    def _substitute_usage(self, msg: dict, k: int) -> dict:
        """Token counts for the substitute: the replaced reply's when the text is the same; otherwise its
        prompt size with the substitute's own estimated length; ``{}`` when nothing was recorded."""
        rec = self.rec
        logged = (rec.usage[k] if rec.usage and k < len(rec.usage) else None) or {}
        if not logged:
            return {}
        if self.turn < len(rec.messages) and _same_reply(msg, rec.messages[self.turn]):
            return dict(logged)
        cleaned, _ = _clean_message(msg, self.turn)
        return {"prompt_tokens": logged["prompt_tokens"], "completion_tokens": _completion_tokens(cleaned)}

    def _time(self, k: int, messages: list[dict], tools: list[dict] | None) -> float:
        """How long the logged agent took for its k-th reply (the substitute takes the replaced reply's time)."""
        rec = self.rec
        if rec.model_ms is not None and k < len(rec.model_ms):
            return float(rec.model_ms[k])
        if rec.model in LOCAL_AGENTS:
            return float(mock_policy.respond(rec.model, messages, tools)["mock_latency_ms"])
        return 0.0

    def _response(self, msg: dict, k: int, messages: list[dict], tools: list[dict] | None,
                  ms: float | None = None, usage: dict | None = None) -> dict:  # fmt: skip
        if ms is None:
            ms = self._time(k, messages, tools)
        if usage is None:
            usage = (self.rec.usage[k] if self.rec.usage and k < len(self.rec.usage) else None) or {}
        return {"choices": [{"message": msg}], "usage": usage, "workshop": {"model_ms": ms}}


def _first_difference(logged: list[dict], replayed: list[dict]) -> int | None:
    """Index of the first caller or tool message where the replay differs from the log, or None."""
    for i, m in enumerate(logged):
        if m.get("role") == "assistant":
            continue
        if i >= len(replayed) or replayed[i] != m:
            return i
    return None


def _mismatch(rec: _Record, i: int, replayed: list[dict]) -> ReplayMismatch:
    got = replayed[i] if i < len(replayed) else "(the call had already ended)"
    return ReplayMismatch(
        f"replay of {rec.call_id} is not faithful at message {i}: the log has {rec.messages[i]!r}, "
        f"the replay gave {got!r}"
    )


def _conditions(setup: str, switches: Switches | None, policy: Policy, patience: str) -> tuple:
    """What decides how the caller and the tools answer, in a comparable form."""
    if switches is None and setup != "workflow":
        switches = Switches.from_setup(setup)
    if switches is not None:
        switches = replace(switches, patience=None)  # compared on its own below
    return (setup if switches is None else "switches", switches, policy, patience)


def replay(
    log_or_result: dict | CallResult,
    turn: int,
    message: dict | str | None = None,
    model: str | None = None,
    chat: ChatFn | None = None,
    switches: Switches | None = None,
    policy: Policy | None = None,
) -> CallResult:
    """Replay a logged call up to ``turn``, put ``message`` there, let ``model`` finish, and score it.

    Args:
        log_or_result: a logged call (a dict from ``logs.jsonl`` or ``CallResult.to_log()``) or a
            :class:`~bankdesk.sim.CallResult`.
        turn: index in ``log["messages"]`` of the agent message to replace, or ``len(log["messages"])``
            to replay the whole call.
        message: the agent message to use at ``turn`` (an OpenAI assistant message, or just its text);
            ``None`` lets ``model`` write it. It may carry ``latency_ms``; otherwise it takes the time
            of the message it replaces.
        model: the agent that finishes the call: a local agent (``"oracle"``, ``"logged-agent"``) or any
            model reached through ``chat``. Default: the model that made the logged call.
        chat: chat function for ``model`` (default as in :func:`~bankdesk.sim.run_call`).
        switches: conditions for the replay (default: the logged call's own). They replace the logged
            setup entirely: ``Switches.from_setup(log["setup"])`` is the logged setup to start from. The
            caller's patience model is the logged call's unless ``switches.patience`` names another.
        policy: business rules for the replay (default: the logged call's).

    Returns:
        The replayed call, scored, with ``result.replay`` saying what was replayed and
        ``result.replay["diverged_at"]``: the first message before ``turn`` where the caller or a tool
        answered differently from the log (only possible with other switches or policy), or ``None``.

    Raises:
        ReplayMismatch: the rebuilt call does not reproduce the log under the logged call's own
            conditions (the log was edited, or was made with different simulator code).
    """
    rec = _record(log_or_result)
    n = len(rec.messages)
    if not isinstance(turn, int) or not 0 < turn <= n:
        raise ValueError(f"turn must be between 1 and {n} (the number of logged messages), not {turn!r}")
    if turn < n and rec.messages[turn].get("role") != "assistant":
        raise ValueError(
            f"message {turn} of {rec.call_id} is a {rec.messages[turn].get('role')} message: give the index "
            f"of an agent message, or {n} to replay the whole call"
        )
    if isinstance(message, str):
        message = {"role": "assistant", "content": message}
    if message is not None and not (message.get("content") or message.get("tool_calls")):
        raise ValueError("message needs content, tool_calls or both")
    model = model or rec.model
    pol = policy or rec.policy
    sw = switches if switches is not None else rec.switches
    if sw is not None and rec.setup == "workflow":
        raise ValueError("a workflow call cannot be replayed with switches (switches have no workflow steps)")
    setup = rec.setup if sw is None else "standard"
    patience = sw.patience if sw is not None and sw.patience else rec.patience  # the log's own by default
    same = _conditions(rec.setup, rec.switches, rec.policy, rec.patience) == _conditions(
        setup, sw, pol, patience
    )

    script = _Script(rec, turn, message, model, chat)
    res = _play(model, rec.scenario, pol, setup, script, 0.0, sw, rec.trial, patience)
    if script.problem:
        raise ReplayMismatch(script.problem)
    if res.error and len(res.messages) - 1 < turn:
        raise RuntimeError(f"replay of {rec.call_id} failed before message {turn}: {res.error}")
    diverged = _first_difference(rec.messages[:turn], res.messages[1:])
    if diverged is not None:
        if same:
            raise _mismatch(rec, diverged, res.messages[1:])
        # The new conditions changed an answer. Check that, under the logged conditions, the same
        # messages reproduce the log exactly: then the difference is the conditions' doing.
        check_script = _Script(rec, turn, None, rec.model, None, stop=True)
        check = _play(
            rec.model,
            rec.scenario,
            rec.policy,
            rec.setup,
            check_script,
            0.0,
            rec.switches,
            rec.trial,
            rec.patience,
        )
        if check_script.problem:
            raise ReplayMismatch(check_script.problem)
        d = _first_difference(rec.messages[:turn], check.messages[1:])
        if d is not None:
            raise _mismatch(rec, d, check.messages[1:])
    res.replay = {
        "call_id": rec.call_id,
        "logged_model": rec.model,
        "turn": turn,
        "substituted": script.substituted,
        "message": message if script.substituted else None,
        "diverged_at": diverged,
        "logged_times": script.times,
    }
    return res


__all__ = ["ReplayMismatch", "replay"]
