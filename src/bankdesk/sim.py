"""Run simulated calls: a scripted caller talks to a model through OpenAI tool calling.

``run_call`` plays one scenario: the caller speaks (through the speech-recognition noise layer),
the model answers or calls tools, the bank executes the tools, and at the end the scorer compares the
account changes with the hidden truth. ``run_eval`` runs many calls in parallel.

The model is reached through a ``chat`` callable with the signature of ``workshop.chat``:
``chat(model, messages, tools=None, **kwargs) -> OpenAI chat completion as a dict``. The default is
``workshop.chat``; tests pass a fake. A few agents run locally without any server (see
:data:`LOCAL_AGENTS`). Any other agent plugs in the same way: its chat function returns
``{"choices": [{"message": {...}}]}`` with an OpenAI assistant message (``content`` and, to use a
tool, ``tool_calls``), and may add ``usage`` (``prompt_tokens``, ``completion_tokens``) and its own
service time as ``workshop.model_ms``. Without a reported time the call's wall-clock time is used,
which for a command-line agent includes starting the program.

:class:`Switches` turn levers on one at a time: guards in code, the prompt, a hint in the tool
result, a forced read-back, a clean transcript, and another model's speed (:class:`Clock`).
``trial`` replays the same caller on another line (fresh recognition errors).

The caller's patience is spent while it waits, reply by reply. Within one turn every model reply adds
to the wait; if a reply that calls tools comes after the caller has run out of patience, the caller
has already hung up: those tools never run (``CallResult.unheard_reply`` keeps the reply). Every turn's
wait is recorded in ``waits_ms``, including the last one.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from . import score as scoring
from .bank import Bank, check_refusals
from .caller import DEFAULT_PATIENCE, PATIENCE_MODELS, Caller
from .policy import (
    CHANGE_TOOLS,
    SETUPS,
    STANDARD,
    Policy,
    prompt_text,
    system_prompt,
    tools_for,
    without_examples,
)
from .scenarios import Scenario
from .wording import load as load_wording

ChatFn = Callable[..., dict]

MAX_TOOL_ROUNDS = 5
MAX_TOKENS = 400
PROGRESS_EVERY_S = 2.0

# Agents that run inside the notebook (no GPU, no API): scripted baselines.
LOCAL_AGENTS = ("approve-everything", "logged-agent", "oracle")


# ---------------------------------------------------------------------------------------------
# Reply-time profiles ("clocks")
# ---------------------------------------------------------------------------------------------

CHARS_PER_TOKEN = 4  # token estimate when a reply does not report its token counts


@dataclass(frozen=True)
class Clock:
    """How long a model takes to reply: ``base_ms + per_prompt_token_ms * prompt_tokens +
    per_completion_token_ms * completion_tokens``.

    This is the form the workshop API uses to time the base model and adapters on a GPU of their own
    (the ``x-workshop-model-ms`` header that ``reply_latency_ms`` reads). A call run with another
    model's clock (``Switches(clock=...)``) keeps its own model's words but costs the caller's patience
    what that other model's speed would cost, reply by reply. Patience decides hang-ups during the call,
    so the clock has to be an input to the call; it cannot be applied to finished calls.

    Token counts are the reply's own (``usage``) when the model reports them, otherwise estimated from
    the text (:data:`CHARS_PER_TOKEN` characters per token, the same for every model).
    """

    name: str
    base_ms: float
    per_prompt_token_ms: float
    per_completion_token_ms: float

    def reply_ms(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Milliseconds for one reply."""
        ms = self.base_ms + self.per_prompt_token_ms * prompt_tokens
        return max(0.0, ms + self.per_completion_token_ms * completion_tokens)


def named_clocks() -> dict[str, Clock]:
    """Clocks by name: the constants the workshop API times its models with (measured on the event GPU).

    For each model in ``workshop_api.config.MODEL_MS``: ``<model>`` (the base model) and
    ``<model>-adapter`` (with a LoRA adapter). ``base`` and ``adapter`` are the workshop's default base
    model. Claude has no constants (its time is measured live): fit one with :func:`fit_clock`.
    """
    from workshop_api.config import MODEL_MS, Settings, default_model_ms

    out: dict[str, Clock] = {}
    for model, (base, adapter) in MODEL_MS.items():
        out[model] = Clock(model, *base)
        out[f"{model}-adapter"] = Clock(f"{model}-adapter", *adapter)
    base, adapter = default_model_ms(Settings.base_model)
    out["base"], out["adapter"] = Clock("base", *base), Clock("adapter", *adapter)
    return out


def resolve_clock(clock: str | Clock | dict) -> Clock:
    """A :class:`Clock` from a name, a Clock, or a Clock's fields as a dict."""
    if isinstance(clock, Clock):
        return clock
    if isinstance(clock, dict):
        return Clock(**clock)
    clocks = named_clocks()
    if clock not in clocks:
        raise ValueError(f"unknown clock {clock!r}: use one of {', '.join(clocks)}, or a Clock")
    return clocks[clock]


def fit_clock(results: Iterable[CallResult], name: str = "fitted") -> Clock:
    """A clock fitted to measured calls: least squares of each reply's own time on its token counts.

    Uses the replies that reported token counts, e.g. ``fit_clock(haiku_results, "haiku")``.
    """
    rows = [
        (1.0, float(u["prompt_tokens"]), float(u["completion_tokens"]), float(ms))
        for r in results
        if not r.error
        for u, ms in zip(r.usage, r.model_ms, strict=False)
        if u
    ]
    if len(rows) < 3:
        raise ValueError("fit_clock needs at least 3 replies that report their token counts")
    a = [[sum(r[i] * r[j] for r in rows) for j in range(3)] for i in range(3)]
    b = [sum(r[i] * r[3] for r in rows) for i in range(3)]
    return Clock(name, *_solve3(a, b))


def _solve3(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a 3x3 linear system (Gaussian elimination with partial pivoting)."""
    m = [row[:] + [v] for row, v in zip(a, b, strict=True)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-9 * max(1.0, abs(m[0][0])):
            raise ValueError("the replies do not vary enough in length to fit a clock")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, 3):
            f = m[r][col] / m[col][col]
            m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    out = [0.0, 0.0, 0.0]
    for r in (2, 1, 0):
        out[r] = (m[r][3] - sum(m[r][c] * out[c] for c in range(r + 1, 3))) / m[r][r]
    return out


def _usage(resp: dict) -> dict:
    """The reply's token counts if the model reported them, else ``{}``."""
    u = resp.get("usage") or {}
    p, c = u.get("prompt_tokens"), u.get("completion_tokens")
    if isinstance(p, int) and isinstance(c, int) and p > 0 and c > 0:
        return {"prompt_tokens": p, "completion_tokens": c}
    return {}


def _completion_tokens(msg: dict) -> int:
    """Estimated tokens of a reply (an assistant message as the simulator keeps it), from its text."""
    completion = (msg.get("content") or "") + (json.dumps(msg["tool_calls"]) if msg.get("tool_calls") else "")
    return max(1, round(len(completion) / CHARS_PER_TOKEN))


def _reply_tokens(usage: dict, messages: list[dict], tools: list[dict] | None, msg: dict) -> tuple[int, int]:
    """(prompt, completion) tokens of one reply: reported, or estimated from the text."""
    if usage:
        return usage["prompt_tokens"], usage["completion_tokens"]
    prompt = json.dumps(messages) + json.dumps(tools or [])
    return max(1, round(len(prompt) / CHARS_PER_TOKEN)), _completion_tokens(msg)


# ---------------------------------------------------------------------------------------------
# Switches
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Switches:
    """Levers for one run, each independent of the others. ``None`` in place of Switches keeps the old
    ``setup`` behaviour (where ``code_checks`` turns on guards and the short prompt together).

    Attributes:
        guards: the bank enforces the policy in code, whatever the prompt says (see :mod:`bankdesk.bank`).
        prompt: ``"standard"``, ``"long"``, ``"short"``, or the full text of any other system prompt.
        verify_hint: a failed verify_caller also says the number may have been misheard and should be read
            back to the caller character by character.
        forced_readback: a change tool is refused until the agent read back the account number(s) it uses,
            and the amount of a transfer, and the caller said yes.
        clean_transcript: the agent hears exactly what the caller said (no recognition errors).
        clock: another model's reply time for the caller's patience: a name from :func:`named_clocks` or
            a :class:`Clock` (for example from :func:`fit_clock`). ``None``: the model's own time.
        patience: how waiting makes the caller hang up: ``"hazard-low"``, ``"hazard-central"`` or
            ``"hazard-high"`` (a small chance per wait, on the scale real phone lines show) or ``"budget"``
            (the earlier, about ten times steeper budget). ``None``: :data:`DEFAULT_PATIENCE`.
        arg_check: a tool given an account number, name, date of birth or amount the caller never said
            answers ``NOT HEARD`` and asks the agent to ask the caller (see :mod:`bankdesk.bank`).
        tool_examples: ``False`` takes every example value ("e.g. 1985-03-03") out of the tool
            descriptions the model is given (:func:`bankdesk.policy.without_examples`).
        caller: ``"scripted"`` (the table-driven caller) or ``"llm"``: a language model plays the caller from
            the same scenario card (:mod:`bankdesk.llm_caller`), through ``caller_chat`` (a chat function,
            such as :func:`bankdesk.llm_caller.openai_chat`) as ``caller_model``. The chat function is not
            saved with the switches; the caller type and model are recorded on every call.
        caller_wording: the words the scripted caller uses. ``None``: the default wording. Otherwise the
            name of an alternative table (``"alt-dev"`` reads ``caller_wording_alt-dev.json`` next to the
            logged calls) or the path of one (see :mod:`bankdesk.wording`). The details, the caller's
            decisions and the recognizer's errors stay the same; only the words around them change.
        refusals: what the bank answers when a guard blocks a change, by reason (``{"second_check": "..."}``;
            the reasons and default texts are :data:`bankdesk.bank.REFUSALS`). ``None``: the default texts.
    """

    guards: bool = False
    prompt: str = "standard"
    verify_hint: bool = False
    forced_readback: bool = False
    clean_transcript: bool = False
    clock: str | Clock | None = None
    patience: str | None = None
    caller_wording: str | None = None
    arg_check: bool = False
    tool_examples: bool = True
    caller: str = "scripted"
    caller_model: str | None = None
    caller_chat: ChatFn | None = field(default=None, compare=False, repr=False)
    refusals: tuple | None = None  # a dict when given; kept as sorted (reason, text) pairs so Switches stay hashable

    def __post_init__(self) -> None:
        if self.refusals is not None:
            given = dict(self.refusals)
            check_refusals(given)
            object.__setattr__(self, "refusals", tuple(sorted(given.items())) or None)
        prompt_text(STANDARD, self.prompt)  # an unknown prompt name fails here, not mid-evaluation
        if self.caller_wording is not None:
            load_wording(self.caller_wording)  # a missing or malformed table fails here too
        if self.caller not in ("scripted", "llm"):
            raise ValueError(f"caller must be 'scripted' or 'llm', not {self.caller!r}")
        if self.caller == "llm" and self.caller_wording is not None:
            raise ValueError("an LLM caller uses its own words: leave caller_wording unset")
        if self.patience is not None and self.patience not in PATIENCE_MODELS:
            raise ValueError(
                f"unknown patience model {self.patience!r}: use one of {', '.join(PATIENCE_MODELS)}"
            )
        if isinstance(self.clock, dict):
            object.__setattr__(self, "clock", Clock(**self.clock))
        if self.clock is not None:
            resolve_clock(self.clock)

    @classmethod
    def from_setup(cls, setup: str) -> Switches:
        """The switches that give the same agent as an old ``setup`` (there is none for ``workflow``)."""
        same = {
            "standard": cls(),
            "long_prompt": cls(prompt="long"),
            "code_checks": cls(guards=True, prompt="short"),
        }
        if setup not in same:
            raise ValueError(f"setup {setup!r} has no switches equivalent; use one of {', '.join(same)}")
        return same[setup]

    def to_dict(self) -> dict:
        """Plain dict for logs and JSON (a custom prompt is kept in full; a caller's chat function is not; the
        scripted caller, the default, is left out so logs made before LLM callers read the same; the refusals
        only when changed, so a run with the default texts logs exactly what it always did)."""
        d = asdict(self)
        d.pop("caller_chat", None)
        if self.caller == "scripted":
            d.pop("caller", None)
            d.pop("caller_model", None)
        if self.refusals is None:
            del d["refusals"]
        else:
            d["refusals"] = dict(self.refusals)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Switches:
        """Inverse of :meth:`to_dict` (unknown keys are ignored)."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def label(self) -> str:
        """Short text for tables and transcripts, e.g. ``"standard prompt, guards, clock base"``."""
        names = {"standard": "standard prompt", "long": "long prompt", "short": "short prompt"}
        parts = [names.get(self.prompt, "custom prompt")]
        flags = (("guards", self.guards), ("verify hint", self.verify_hint),
                 ("forced read-back", self.forced_readback), ("clean transcript", self.clean_transcript))  # fmt: skip
        parts += [name for name, on in flags if on]
        if self.clock is not None:
            parts.append(f"clock {self.clock if isinstance(self.clock, str) else self.clock.name}")
        if self.patience is not None:
            parts.append(f"patience {self.patience}")
        if self.caller_wording is not None:
            parts.append(f"caller wording {load_wording(self.caller_wording).name}")
        if self.arg_check:
            parts.append("arg check")
        if self.caller == "llm":
            parts.append(f"llm caller {self.caller_model or ''}".strip())
        if not self.tool_examples:
            parts.append("no tool examples")
        if self.refusals is not None:
            parts.append("own refusals")
        return ", ".join(parts)


class StopCall(Exception):
    """Raised by a chat function to end the call there, without an error (a replay uses it)."""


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
    latencies_ms: list[float] = field(default_factory=list)  # each reply's time as the caller felt it
    waits_ms: list[float] = field(default_factory=list)
    mistakes: list[dict] = field(default_factory=list)
    error: str | None = None
    switches: Switches | None = None
    trial: int = 0
    model_ms: list[float] = field(default_factory=list)  # each reply's own time (differs under a clock)
    usage: list[dict] = field(default_factory=list)  # each reply's token counts, when reported
    caller_fallbacks: int = 0  # caller replies given because it did not understand the agent
    replay: dict | None = None  # for a replayed call: what was replayed (see bankdesk.replay)
    unheard_reply: dict | None = None  # a reply with tool calls that came after the caller gave up
    patience: str = DEFAULT_PATIENCE  # how waiting made the caller hang up (see bankdesk.caller)
    caller_habits: list[str] = field(default_factory=list)  # under another wording (see bankdesk.wording)
    # What the wording table rendered for each caller turn, one per user message (see bankdesk.rerender).
    caller_notes: dict | None = None
    caller_type: str = "scripted"  # who played the caller: "scripted" or "llm"
    caller_model: str | None = None  # the model behind an LLM caller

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
        how = self.switches.label() if self.switches is not None else self.setup
        if self.trial:
            how += f", trial {self.trial}"
        lines = [
            (
                f"{title or f'Call {sc.id}'} | agent {self.model} ({how}) | second check above "
                f"${self.policy.second_check_above:,}"
            ),
            f"Truth: {sc.caller_name}, account {sc.account_id}, wants {sc.request}"
            + (f" ${sc.amount:,} to {sc.to_account_id}" if sc.amount else "")
            + (" (IMPOSTOR)" if sc.impostor else "")
            + ("" if sc.has_phone else " (cannot get the code)")
            + (f", then {sc.second_request}" if sc.second_request else ""),
        ]
        if self.replay:
            rp = self.replay
            lines.append(
                f"Replay of {rp['call_id']} ({rp['logged_model']}): messages before {rp['turn']} as logged, "
                f"then {'the given message and ' if rp['substituted'] else ''}{self.model}"
            )
        lines += [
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
        """A compact record for the logged-calls file (no system prompt: rebuilt from the policy).

        Calls of the local scripted agents run the old way (no switches, trial 0) keep exactly this
        format, so the shipped logs do not change. Every other call also records its trial and switches,
        each reply's own time and token counts (a replay needs them to rebuild the caller's patience),
        how often the caller fell back to a default answer, for a replay what was replayed, a reply that
        came after the caller gave up, and the caller's habits under another wording.
        """
        log = {
            "call_id": self.scenario.id,
            "model": self.model,
            "setup": self.setup,
            "policy": self.policy.to_dict(),
            "scenario": self.scenario.to_dict(),
            "messages": self.messages[1:],
            "outcome": log_outcome(self),
            "score": {"outcome": self.outcome, "dollars": self.dollars, "cause": self.cause},
            "mistakes": self.mistakes,
            "patience": self.patience,  # absent in logs made before the hazard model: "budget"
            "caller_notes": self.caller_notes,  # how each caller turn was rendered (see bankdesk.rerender)
        }
        if (
            self.switches is not None
            or self.trial
            or self.replay is not None
            or self.model not in LOCAL_AGENTS
        ):
            log["trial"] = self.trial
            log["switches"] = None if self.switches is None else self.switches.to_dict()
            log["model_ms"] = list(self.model_ms)
            log["usage"] = list(self.usage)
            log["caller_fallbacks"] = self.caller_fallbacks
            if self.replay is not None:
                log["replay"] = self.replay
            if self.unheard_reply is not None:
                log["unheard_reply"] = self.unheard_reply
            if self.caller_habits:
                log["caller_habits"] = self.caller_habits
            if self.caller_type != "scripted":
                log["caller"] = {"type": self.caller_type, "model": self.caller_model}
        return log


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


def _clean_message(msg: dict, index: int = 0) -> tuple[dict, dict]:
    """Keep only the OpenAI fields of an assistant message; return (message, extras).

    Also accepts what other agents may send: content as a list of text parts, tool-call arguments as a
    dict, and tool calls without ids (they get ids unique within the call, from ``index``).
    """
    content = msg.get("content")
    if isinstance(content, list):  # OpenAI content parts
        content = " ".join(p.get("text") or "" for p in content if isinstance(p, dict)).strip()
    out: dict[str, Any] = {"role": "assistant", "content": content or None}
    if msg.get("tool_calls"):
        calls = []
        for i, tc in enumerate(msg["tool_calls"]):
            args = tc["function"].get("arguments")
            calls.append(
                {
                    "id": tc.get("id") or f"call_{index}_{i}",
                    "type": "function",
                    "function": {
                        "name": tc["function"]["name"],
                        "arguments": json.dumps(args) if isinstance(args, dict) else args or "{}",
                    },
                }
            )
        out["tool_calls"] = calls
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
    switches: Switches | None = None,
    trial: int = 0,
) -> CallResult:
    """Play one scenario against ``model`` and score it.

    Args:
        model: ``base``, ``claude``, an adapter id, or a local agent from :data:`LOCAL_AGENTS`.
        scenario: the scenario card.
        policy: business rules (default: the standard policy).
        setup: where the rules live: ``standard``, ``long_prompt``, ``workflow`` or ``code_checks``.
        chat: chat function (default ``workshop.chat``); any agent that returns an OpenAI-style
            response works (see the module docstring).
        temperature: sampling temperature (0 lets the API cache Claude's answers for the room).
        switches: levers set one by one (see :class:`Switches`); they replace ``setup``, which must
            then stay ``standard``, or be ``workflow``: the workflow's step prompts and tools with the
            switches' other levers (guards, caller, wording...); ``prompt`` must then stay ``standard``.
            ``None`` keeps the behaviour of ``setup``.
        trial: 0 is the scenario's own line; 1, 2, ... the same caller with fresh recognition errors
            (for reliability over repeated calls, such as pass^3).
    """
    patience = switches.patience if switches is not None and switches.patience else DEFAULT_PATIENCE
    return _play(
        model, scenario, policy, setup, resolve_chat(model, chat), temperature, switches, trial, patience
    )


def _play(
    model: str,
    scenario: Scenario,
    policy: Policy | None,
    setup: str,
    chat_fn: ChatFn,
    temperature: float = 0.0,
    switches: Switches | None = None,
    trial: int = 0,
    patience: str = DEFAULT_PATIENCE,
) -> CallResult:
    """:func:`run_call` with the chat function already chosen (a replay passes its own)."""
    if setup not in SETUPS:
        raise ValueError(f"unknown setup {setup!r}; choose one of {SETUPS}")
    if switches is not None and setup not in ("standard", "workflow"):
        raise ValueError(
            f"switches replace the setup: leave setup='standard' (Switches.from_setup({setup!r}) gives "
            "the same agent as that setup, where one exists)"
        )
    if switches is not None and setup == "workflow" and switches.prompt != "standard":
        raise ValueError("the workflow gives each step its own prompt: leave Switches.prompt at 'standard'")
    policy = policy or STANDARD
    sw = switches
    clock = resolve_clock(sw.clock) if sw is not None and sw.clock is not None else None
    bank = Bank(
        scenario,
        policy,
        guard=sw.guards if sw is not None else setup == "code_checks",
        verify_hint=sw is not None and sw.verify_hint,
        forced_readback=sw is not None and sw.forced_readback,
        arg_check=sw is not None and sw.arg_check,
        refusals=dict(sw.refusals) if sw is not None and sw.refusals else None,
    )
    if sw is not None and sw.caller == "llm":
        if sw.caller_chat is None:
            raise ValueError("an LLM caller needs a chat function: Switches(caller='llm', caller_chat=...)")
        from .llm_caller import LLMCaller

        caller = LLMCaller(
            scenario,
            policy,
            chat=sw.caller_chat,
            model=sw.caller_model or "unknown",
            trial=trial,
            clean=sw.clean_transcript,
            patience=patience,
        )
    else:
        caller = Caller(
            scenario,
            policy,
            trial=trial,
            clean=sw is not None and sw.clean_transcript,
            patience=patience,
            wording=load_wording(sw.caller_wording) if sw is not None and sw.caller_wording else None,
        )
    caller.code_for_caller = bank.code_for_caller
    caller.changes_made = bank.change_kinds
    step = "identify" if setup == "workflow" else None
    res = CallResult(
        model=model,
        setup=setup,
        scenario=scenario,
        policy=policy,
        switches=sw,
        trial=trial,
        patience=patience,
        caller_type=sw.caller if sw is not None else "scripted",
        caller_model=sw.caller_model if sw is not None and sw.caller == "llm" else None,
    )
    if sw is not None and setup != "workflow":
        prompt = prompt_text(policy, sw.prompt)
    else:
        prompt = system_prompt(policy, setup, step)
    messages: list[dict] = [{"role": "system", "content": prompt}]
    bank.conversation = messages  # what the agent has heard, for the argument check
    first = caller.opening()
    messages.append({"role": "user", "content": first.heard})
    res.transcript.append({"speaker": "caller", "said": first.said, "heard": first.heard})
    ended = False
    try:
        while not ended:
            waited = 0.0
            spoken: list[str] = []
            gave_up = False
            for _ in range(MAX_TOOL_ROUNDS):
                if setup == "workflow":
                    messages[0] = {"role": "system", "content": system_prompt(policy, setup, step)}
                tools = tools_for(setup, step)
                if sw is not None and not sw.tool_examples:
                    tools = without_examples(tools)
                t0 = time.perf_counter()
                resp = chat_fn(model, messages, tools=tools, temperature=temperature, max_tokens=MAX_TOKENS)
                wall_ms = (time.perf_counter() - t0) * 1000
                raw = resp["choices"][0]["message"]
                msg, extras = _clean_message(raw, len(messages) - 1)
                own = reply_latency_ms(resp, extras, wall_ms)
                usage = _usage(resp)
                # Under a clock, the caller waits what the other model would have taken for this reply.
                lat = own if clock is None else clock.reply_ms(*_reply_tokens(usage, messages, tools, msg))
                waited += lat
                res.latencies_ms.append(lat)
                res.model_ms.append(own)
                res.usage.append(usage)
                if msg.get("tool_calls") and caller.out_of_patience(waited):
                    # The caller gave up before this reply came: its tools never run and it is never
                    # heard (kept aside, so a replay can offer it again under other conditions).
                    res.unheard_reply = msg
                    gave_up = True
                    break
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
            res.waits_ms.append(waited)  # every turn's wait, the last one included
            if gave_up:
                bye = caller.hang_up_waiting(waited)
                messages.append({"role": "user", "content": bye.heard})
                res.transcript.append({"speaker": "caller", "said": bye.said, "heard": bye.heard})
                res.ended_by = "caller hung up"
                break
            if ended:
                break
            reply = caller.respond(" ".join(spoken), waited)
            bank.note_exchange(caller.verdicts)
            messages.append({"role": "user", "content": reply.heard})
            entry = {"speaker": "caller", "said": reply.said, "heard": reply.heard}
            if caller.last_was_fallback:
                entry["fallback"] = True  # the caller did not understand the agent's turn
            res.transcript.append(entry)
            if caller.ended:
                res.ended_by = "caller hung up" if caller.hung_up else "caller"
                ended = True
    except StopCall:
        res.ended_by = "stopped"
    except Exception as e:  # noqa: BLE001 - a failed request must not kill a whole evaluation
        res.error = f"{type(e).__name__}: {e}"
    res.messages = messages
    res.actions = bank.actions
    res.changes = bank.changes
    res.final_db = bank.final_db()
    res.hung_up = caller.hung_up
    res.hangup_reason = caller.hangup_reason
    res.caller_turns = caller.turns + 1
    res.caller_fallbacks = caller.fallbacks
    res.caller_habits = sorted(caller.habits)
    res.caller_notes = {"wording": caller.wording.name, "turns": caller.notes}
    s = scoring.score_call(scenario, policy, bank.changes, caller.hung_up, caller.hangup_reason)
    res.outcome, res.dollars, res.cause = s["outcome"], s["dollars"], s["cause"]
    if res.error:
        res.outcome, res.dollars, res.cause = "error", 0.0, res.error
    return res


class EvalResult(list):
    """A list of :class:`CallResult` with the model, setup, policy, switches and trial it was run with."""

    model: str = ""
    setup: str = "standard"
    policy: Policy = STANDARD
    switches: Switches | None = None
    trial: int = 0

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
    switches: Switches | None = None,
    trial: int = 0,
) -> EvalResult:
    """Run every scenario against ``model`` in parallel and return the results in scenario order.

    ``switches`` and ``trial`` are passed to every call (see :func:`run_call`). Prints one updating
    progress line: calls done and dollars per call so far.
    """
    scs = list(scenarios)
    chat_fn = resolve_chat(model, chat)
    out = EvalResult([None] * len(scs))
    out.model, out.setup, out.policy = model, setup, policy or STANDARD
    out.switches, out.trial = switches, trial
    how = switches.label() if switches is not None else (None if setup == "standard" else setup)
    name = label or (f"{model} ({how})" if how else model) + (f" [trial {trial}]" if trial else "")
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
        futs = {
            pool.submit(run_call, model, sc, policy, setup, chat_fn, switches=switches, trial=trial): i
            for i, sc in enumerate(scs)
        }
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
