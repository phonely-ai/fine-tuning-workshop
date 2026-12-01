"""Small helpers that keep the notebooks short: the pool, the base model, the task, predictions, printing.

Notebook 00 uses the display helpers; notebooks 01 and 02 use :mod:`bankdesk.audit`. ``bankdesk.fixes`` and
``bankdesk.make_baselines`` (the organisers' tools) use the rest. Everything that talks to the workshop service
imports ``workshop`` lazily, so this module also loads where the SDK is not installed.
"""

from __future__ import annotations

import json
import re
from collections import Counter

from . import score
from .policy import STANDARD, Policy, system_prompt
from .scenarios import Scenario, should_refuse

SETUP_NAMES = {
    "standard": "the standard prompt",
    "long_prompt": "one long prompt with every rule and examples",
    "workflow": "a workflow: one short prompt per step (identify, handle, wrap up)",
    "code_checks": "a short prompt plus policy checks in code",
}
LAB_SETUPS = ("long_prompt", "workflow", "code_checks")  # Claude's setups that make_baselines warms the cache for
MAX_NAME = 48  # adapter names: 1 to 48 lowercase letters, digits or dashes


def _ws():
    import workshop

    return workshop


# ---------------------------------------------------------------------------------------------
# 00: the pool, the base model, a scenario card, the prompt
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
    try:
        full = base_model_id()
    except Exception:  # noqa: BLE001 - no service reachable: say so and carry on
        print("The workshop service is not reachable, so the base model cannot be named here.")
        return
    size = model_size_words(full)
    print(f"The base model today: {short_model_name(full)} ({full})" + (f", {size}." if size else "."))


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
    try:
        st = _ws().status()
    except Exception:  # noqa: BLE001 - no service reachable (a laptop offline): say so and carry on
        print("The training queue is not reachable from here.")
        return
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
        f"Caller profile {sc.id}",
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
        lines.append(f"  other people's accounts a misheard number could reach: {', '.join(look)}")
    print("\n".join(lines))


def show_prompt(setup: str = "standard", policy: Policy = STANDARD) -> None:
    """Print the system prompt for a setup."""
    print(system_prompt(policy, setup))


def play(model: str, card: Scenario, policy: Policy = STANDARD):
    """Run one call with ``model`` and print it, then say what answered: the real model (and, for Claude, how many
    replies came from the room's cache, whose waits are the original calls' times) or a scripted stand-in (on a
    laptop, where replies and waits are a script's)."""
    from . import sim

    replies: list[tuple[str, str | None]] = []
    base = sim.default_chat()

    def chat(m: str, messages: list[dict], tools: list[dict] | None = None, **kwargs) -> dict:
        resp = base(m, messages, tools=tools, **kwargs)
        replies.append(_backend_of(resp))
        return resp

    r = sim.run_call(model, card, policy=policy, chat=chat)
    r.show()
    print(served_by(model, replies))
    return r


def _backend_of(resp: dict) -> tuple[str, str | None]:
    """(backend, cache) of one reply: "stand-in" when a scripted agent answered (the mock replies carry
    ``mock_latency_ms``, or the service says its Claude is a mock)."""
    msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
    info = resp.get("workshop") or {}
    if "mock_latency_ms" in msg or info.get("backend") == "mock":
        return "stand-in", info.get("cache")
    return str(info.get("backend") or "unknown"), info.get("cache")


def served_by(model: str, replies: list[tuple[str, str | None]]) -> str:
    """One line on what answered a call (see :func:`play`)."""
    if not replies:
        return f"Answered by: {model}, a script that runs inside this notebook (no model, no GPU)."
    kinds = Counter(b for b, _ in replies)
    who = "Claude" if model == "claude" else f"the {model} model"
    if kinds.get("stand-in"):
        return (f"Answered by: a scripted stand-in for {who} (laptop mode: no GPU and no Bedrock). The replies and "
                "the waits are a script's, not the real model's.")
    if model == "claude":
        hits = sum(1 for _, c in replies if c == "hit")
        where = "Amazon Bedrock" if kinds.get("bedrock") else ", ".join(sorted(kinds))
        line = f"Answered by: Claude Haiku 5.5 on {where}."
        if hits:
            line += (f" {hits} of {len(replies)} replies came from the room's cache: their waits are the original "
                     "calls' service times, not a new measurement.")
        return line
    return (f"Answered by: {who} on the workshop's GPUs (vLLM). Waits are the model's time on a GPU of its own, "
            "whatever the room's load.")


# ---------------------------------------------------------------------------------------------
# Predictions: record before you see
# ---------------------------------------------------------------------------------------------


def predict_choice(question: str, answer: str, choices: tuple[str, ...]) -> None:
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


# ---------------------------------------------------------------------------------------------
# Printing messages, stored baselines, adapter names (used by bankdesk.fixes and make_baselines)
# ---------------------------------------------------------------------------------------------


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


def load_baselines() -> dict:
    """The precomputed baselines (``baselines.json``, made by ``python -m bankdesk.make_baselines``)."""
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


__all__ = [
    "LAB_SETUPS",
    "SETUP_NAMES",
    "STANDARD",
    "adapter_name",
    "base_model_id",
    "baseline_calls",
    "load_baselines",
    "model_size_words",
    "play",
    "predict_choice",
    "served_by",
    "short_model_name",
    "show_base_model",
    "show_card",
    "show_pool",
    "show_prompt",
    "show_queue",
]
