"""Training data: validation, recipe defaults and caps, and chat-template rendering.

The platform accepts JSONL, one conversational prompt-completion example per line (SPEC.md):

    {"prompt": [{"role": "system"|"user"|"assistant"|"tool", ...}],
     "completion": [{"role": "assistant", "content": "...", "tool_calls"?: [...]}],
     "tools"?: [...]}

Nothing here imports torch, so the agent, the mock trainer and the laptop tests can use it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_EXAMPLES = 20_000
PROMPT_ROLES = ("system", "user", "assistant", "tool")

# name: (default, low, high). lora_alpha defaults to 2 x rank and is only kept positive.
RECIPE_LIMITS: dict[str, tuple[float, float, float]] = {
    "lora_rank": (16, 4, 64),
    "learning_rate": (2e-4, 1e-6, 1e-3),
    "epochs": (1, 1, 3),
    "max_steps": (0, 0, 400),
    "max_seq_len": (2048, 128, 4096),
    "batch_size": (8, 1, 32),
    "seed": (0, 0, 2**31 - 1),
}
INT_FIELDS = ("lora_rank", "lora_alpha", "epochs", "max_steps", "max_seq_len", "batch_size", "seed")


class DataError(ValueError):
    """The training file or recipe is not usable; the message is shown to the attendee."""


def resolve_recipe(recipe: dict[str, Any] | None) -> tuple[dict[str, Any], list[str]]:
    """Fill recipe defaults and clamp to the SPEC caps.

    Returns the resolved recipe and a list of plain-English notes about values that were changed.
    The API enforces its own caps; doing it again here keeps the trainer safe on its own.
    """
    recipe = dict(recipe or {})
    out: dict[str, Any] = {}
    notes: list[str] = []
    for name, (default, low, high) in RECIPE_LIMITS.items():
        raw = recipe.get(name)
        value = default if raw is None else raw
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise DataError(f"recipe.{name} must be a number, not {raw!r}") from None
        if value < low or value > high:
            clamped = min(max(value, low), high)
            notes.append(f"recipe.{name}={raw} is outside {low:g}..{high:g}; using {clamped:g}")
            value = clamped
        out[name] = value
    alpha = recipe.get("lora_alpha")
    if alpha is None:
        out["lora_alpha"] = 2 * int(out["lora_rank"])
    else:
        try:
            out["lora_alpha"] = max(1.0, float(alpha))
        except (TypeError, ValueError):
            raise DataError(f"recipe.lora_alpha must be a number, not {alpha!r}") from None
    for name in INT_FIELDS:
        out[name] = round(out[name])
    out["learning_rate"] = float(out["learning_rate"])
    return out, notes


# --------------------------------------------------------------------------------------------
# Validation and normalisation
# --------------------------------------------------------------------------------------------


def _text(content: Any, where: str) -> str | None:
    """Accept a string, None, or OpenAI content parts (text only) and return a string or None."""
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                parts.append(part["text"])
            else:
                raise DataError(
                    f"{where}: content parts must be text parts ({{'type': 'text', 'text': ...}})"
                )
        return "".join(parts)
    raise DataError(f"{where}: content must be a string")


def _tool_calls(calls: Any, where: str) -> list[dict[str, Any]]:
    """Normalise assistant tool calls to [{"type": "function", "function": {"name", "arguments": dict}}].

    Arguments given as a JSON string are parsed, so every example renders the arguments the same
    way (the chat template prints a dict with `tojson`, which matches what vLLM's tool parser
    returns at inference time).
    """
    if not isinstance(calls, list) or not calls:
        raise DataError(f"{where}: tool_calls must be a non-empty list")
    out = []
    for i, call in enumerate(calls):
        w = f"{where}.tool_calls[{i}]"
        if not isinstance(call, dict):
            raise DataError(f"{w}: must be an object")
        fn = call.get("function", call)
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise DataError(f"{w}: needs function.name")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                raise DataError(f"{w}: function.arguments is not valid JSON") from None
        if not isinstance(args, dict):
            raise DataError(f"{w}: function.arguments must be a JSON object")
        entry: dict[str, Any] = {"type": "function", "function": {"name": fn["name"], "arguments": args}}
        if isinstance(call.get("id"), str):
            entry["id"] = call["id"]
        out.append(entry)
    return out


def _message(msg: Any, where: str, allowed_roles: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(msg, dict):
        raise DataError(f"{where}: each message must be an object")
    role = msg.get("role")
    if role not in allowed_roles:
        raise DataError(f"{where}: role must be one of {', '.join(allowed_roles)} (got {role!r})")
    content = _text(msg.get("content"), where)
    out: dict[str, Any] = {"role": role, "content": content}
    if role == "assistant" and msg.get("tool_calls"):
        out["tool_calls"] = _tool_calls(msg["tool_calls"], where)
    elif msg.get("tool_calls"):
        raise DataError(f"{where}: only assistant messages may have tool_calls")
    if content is None and "tool_calls" not in out:
        raise DataError(f"{where}: message has no content")
    if role == "tool":
        for key in ("tool_call_id", "name"):
            if isinstance(msg.get(key), str):
                out[key] = msg[key]
    if out["content"] is None:
        out["content"] = ""
    return out


def normalize_example(record: Any, where: str = "example") -> dict[str, Any]:
    """Check one training record and return a clean copy (raises DataError with a plain message)."""
    if not isinstance(record, dict):
        raise DataError(f"{where}: must be a JSON object")
    prompt, completion = record.get("prompt"), record.get("completion")
    if not isinstance(prompt, list) or not prompt:
        raise DataError(f"{where}: 'prompt' must be a non-empty list of messages")
    if not isinstance(completion, list) or not completion:
        raise DataError(f"{where}: 'completion' must be a non-empty list of assistant messages")
    out: dict[str, Any] = {
        "prompt": [_message(m, f"{where}.prompt[{i}]", PROMPT_ROLES) for i, m in enumerate(prompt)],
        "completion": [
            _message(m, f"{where}.completion[{i}]", ("assistant",)) for i, m in enumerate(completion)
        ],
    }
    if any(m["role"] == "system" for m in out["prompt"][1:]):
        raise DataError(f"{where}: a system message may only be the first prompt message")
    tools = record.get("tools")
    if tools is not None:
        if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
            raise DataError(f"{where}: 'tools' must be a list of tool definitions")
        if tools:
            out["tools"] = tools
    return out


def load_examples(path: str | Path, max_examples: int = MAX_EXAMPLES) -> list[dict[str, Any]]:
    """Read and validate a JSONL training file. Reports up to five bad lines at once."""
    examples: list[dict[str, Any]] = []
    errors: list[str] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            if len(examples) + len(errors) >= max_examples:
                raise DataError(f"the training file has more than {max_examples} examples")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"line {lineno}: not valid JSON ({e.msg})")
            else:
                try:
                    examples.append(normalize_example(record, where=f"line {lineno}"))
                except DataError as e:
                    errors.append(str(e))
            if len(errors) >= 5:
                break
    if errors:
        more = " (stopped after 5 errors)" if len(errors) >= 5 else ""
        raise DataError("the training file has bad examples: " + "; ".join(errors) + more)
    if not examples:
        raise DataError("the training file has no examples")
    return examples


# --------------------------------------------------------------------------------------------
# Rendering with the model's chat template
# --------------------------------------------------------------------------------------------


def parse_chat_template_kwargs(raw: str | None) -> dict[str, Any]:
    """The CHAT_TEMPLATE_KWARGS setting: a JSON object passed to the chat template.

    The same setting goes to the trainer and to vLLM (`--default-chat-template-kwargs`), so the
    model is trained on exactly the prompts it is served. Example for the Qwen3 hybrid models
    (Qwen3-0.6B, Qwen3-1.7B): '{"enable_thinking": false}'. Empty means {}.
    """
    if raw is None or not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"CHAT_TEMPLATE_KWARGS is not valid JSON ({e.msg}): {raw!r}") from None
    if isinstance(value, dict):
        return value
    raise ValueError(f"CHAT_TEMPLATE_KWARGS must be a JSON object, not {raw!r}")


@dataclass
class Rendered:
    """One tokenised example: token ids and a 0/1 mask that is 1 on completion tokens."""

    input_ids: list[int]
    completion_mask: list[int]
    truncated: bool = False


def _ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list | None,
    add_generation_prompt: bool,
    template_kwargs: dict[str, Any] | None = None,
) -> list[int]:
    out = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        return_dict=True,
        add_generation_prompt=add_generation_prompt,
        **(template_kwargs or {}),
    )
    ids = out["input_ids"]
    if ids and isinstance(ids[0], list):  # some tokenizers return a batch of one
        ids = ids[0]
    return list(ids)


def common_prefix_length(a: list[int], b: list[int]) -> int:
    """Number of leading tokens two sequences share."""
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def render_example(
    tokenizer: Any,
    example: dict[str, Any],
    max_seq_len: int | None = None,
    template_kwargs: dict[str, Any] | None = None,
) -> Rendered | None:
    """Tokenise one normalised example the way TRL 1.19's SFTTrainer does for prompt-completion data.

    The prompt is rendered with the generation prompt (`<|im_start|>assistant\\n`, plus an empty
    `<think>` block when thinking is off), the whole conversation without it; the completion is
    everything after their common prefix, so the loss covers exactly the assistant's reply, its
    tool calls and its end-of-turn token. `template_kwargs` (CHAT_TEMPLATE_KWARGS) go to the chat
    template in both renders, as vLLM does when serving. Returns None if truncation to
    `max_seq_len` leaves no completion token.
    """
    tools = example.get("tools")
    prompt_ids = _ids(tokenizer, example["prompt"], tools, True, template_kwargs)
    full_ids = _ids(tokenizer, example["prompt"] + example["completion"], tools, False, template_kwargs)
    start = common_prefix_length(prompt_ids, full_ids)
    mask = [0] * start + [1] * (len(full_ids) - start)
    truncated = False
    if max_seq_len is not None and len(full_ids) > max_seq_len:
        full_ids, mask, truncated = full_ids[:max_seq_len], mask[:max_seq_len], True
    if not any(mask):
        return None
    return Rendered(full_ids, mask, truncated)
