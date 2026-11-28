"""Translate between OpenAI chat completions and the Amazon Bedrock Converse API.

Pure functions, no I/O, so they are easy to unit-test.

OpenAI request -> Converse request:
- `system` messages (anywhere) -> `system: [{"text": ...}]`
- `user` text (string or text parts) -> `{"role": "user", "content": [{"text": ...}]}`
- `assistant` text and `tool_calls` -> `text` and `toolUse` blocks (arguments parsed from JSON)
- `tool` results -> `toolResult` blocks inside a user turn (consecutive results share one turn)
- consecutive turns with the same role are merged (Converse requires alternation)
- a conversation that starts with the assistant (phone agents greet first) gets a short
  placeholder user turn in front, because Converse requires the first turn to be the user's
- `tools` -> `toolConfig.tools[].toolSpec`; `tool_choice` -> `toolConfig.toolChoice`
- `max_tokens`/`max_completion_tokens` -> `inferenceConfig.maxTokens` (capped); `stop` -> `stopSequences`;
  `temperature`/`top_p` are passed only when the caller allows sampling fields (see Settings)

Converse response -> OpenAI response: text blocks joined into `content`, `toolUse` blocks into
`tool_calls` (same ids), `stopReason` into `finish_reason`, token usage into `usage`.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

CONVERSATION_START = "(The call has connected.)"

_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "content_filtered": "content_filter",
    "guardrail_intervened": "content_filter",
    "refusal": "content_filter",
}


class TranslationError(ValueError):
    """The OpenAI request cannot be expressed in Converse; the message is shown to the user."""


def _text_of(content: Any) -> str:
    """Flatten OpenAI message content (string, None or a list of parts) into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                texts.append(str(part.get("text", "")))
            elif isinstance(part, str):
                texts.append(part)
            else:
                kind = part.get("type") if isinstance(part, dict) else type(part).__name__
                raise TranslationError(f"Message content of type '{kind}' is not supported for model 'claude'.")
        return "\n".join(texts)
    raise TranslationError("Message content must be a string or a list of text parts.")


def _parse_arguments(raw: Any, name: str) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if raw in (None, ""):
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        raise TranslationError(f"The arguments of tool call '{name}' are not valid JSON.") from None
    if not isinstance(value, dict):
        raise TranslationError(f"The arguments of tool call '{name}' must be a JSON object.")
    return value


def _merge_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for turn in turns:
        if not turn["content"]:
            continue
        if merged and merged[-1]["role"] == turn["role"]:
            merged[-1]["content"].extend(turn["content"])
        else:
            merged.append({"role": turn["role"], "content": list(turn["content"])})
    return merged


def _order_tool_results_first(turns: list[dict[str, Any]]) -> None:
    """Within a user turn, Converse wants tool results before any free text."""
    for turn in turns:
        if turn["role"] == "user" and any("toolResult" in b for b in turn["content"]):
            results = [b for b in turn["content"] if "toolResult" in b]
            others = [b for b in turn["content"] if "toolResult" not in b]
            turn["content"] = results + others


def _tool_config(tools: list[dict[str, Any]] | None, tool_choice: Any, has_tool_blocks: bool,
                 forced_choice_allowed: bool) -> dict[str, Any] | None:
    specs = []
    for tool in tools or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if tool.get("type") != "function" or not isinstance(fn, dict) or not fn.get("name"):
            raise TranslationError("Each tool must look like {'type': 'function', 'function': {'name': ...}}.")
        spec: dict[str, Any] = {
            "name": fn["name"],
            "inputSchema": {"json": fn.get("parameters") or {"type": "object", "properties": {}}},
        }
        if fn.get("description"):
            spec["description"] = fn["description"]
        specs.append({"toolSpec": spec})
    if not specs:
        if has_tool_blocks:
            raise TranslationError("The conversation contains tool calls, so the request must also list the tools.")
        return None
    if tool_choice == "none" and not has_tool_blocks:
        return None  # Converse has no "none": leaving the tools out has the same effect.
    config: dict[str, Any] = {"tools": specs}
    choice: dict[str, Any] | None = None
    if tool_choice in (None, "auto", "none"):
        choice = None  # Converse default is auto
    elif tool_choice == "required":
        choice = {"any": {}}
    elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        name = (tool_choice.get("function") or {}).get("name")
        if not name:
            raise TranslationError("tool_choice of type 'function' needs a function name.")
        choice = {"tool": {"name": name}}
    else:
        raise TranslationError(f"Unsupported tool_choice: {tool_choice!r}.")
    if choice is not None and forced_choice_allowed:
        config["toolChoice"] = choice
    return config


def openai_to_converse(
    body: dict[str, Any],
    *,
    model_id: str,
    thinking: bool,
    send_sampling: bool,
    default_max_tokens: int,
    max_tokens_cap: int | None = None,
) -> dict[str, Any]:
    """Build the keyword arguments for `bedrock-runtime.converse` from an OpenAI request body."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise TranslationError("'messages' must be a non-empty list.")

    system: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []
    has_tool_blocks = False
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise TranslationError(f"Message {i} is not an object.")
        role = msg.get("role")
        if role in ("system", "developer"):
            text = _text_of(msg.get("content"))
            if text.strip():
                system.append({"text": text})
        elif role == "user":
            text = _text_of(msg.get("content"))
            turns.append({"role": "user", "content": [{"text": text}] if text.strip() else []})
        elif role == "assistant":
            blocks: list[dict[str, Any]] = []
            text = _text_of(msg.get("content"))
            if text.strip():
                blocks.append({"text": text})
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                name = fn.get("name")
                if not name or not call.get("id"):
                    raise TranslationError(f"Message {i} has a tool call without an id or a function name.")
                blocks.append(
                    {"toolUse": {"toolUseId": call["id"], "name": name, "input": _parse_arguments(fn.get("arguments"), name)}}
                )
                has_tool_blocks = True
            turns.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            call_id = msg.get("tool_call_id")
            if not call_id:
                raise TranslationError(f"Message {i} (role 'tool') needs a 'tool_call_id'.")
            text = _text_of(msg.get("content"))
            turns.append(
                {"role": "user", "content": [{"toolResult": {"toolUseId": call_id, "content": [{"text": text or "(empty)"}]}}]}
            )
            has_tool_blocks = True
        else:
            raise TranslationError(f"Message {i} has an unsupported role {role!r}.")

    merged = _merge_turns(turns)
    if not merged:
        raise TranslationError("The conversation has no user or assistant messages with content.")
    if merged[0]["role"] != "user":
        merged.insert(0, {"role": "user", "content": [{"text": CONVERSATION_START}]})
    _order_tool_results_first(merged)

    request: dict[str, Any] = {"modelId": model_id, "messages": merged}
    if system:
        request["system"] = system

    inference: dict[str, Any] = {}
    max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or default_max_tokens
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, (int, float)) or max_tokens < 1:
        raise TranslationError("'max_tokens' must be a positive whole number.")
    inference["maxTokens"] = min(int(max_tokens), max_tokens_cap) if max_tokens_cap else int(max_tokens)
    if send_sampling and not thinking:
        if body.get("temperature") is not None:
            inference["temperature"] = float(body["temperature"])
        if body.get("top_p") is not None:
            inference["topP"] = float(body["top_p"])
    stop = body.get("stop")
    if stop:
        inference["stopSequences"] = [stop] if isinstance(stop, str) else list(stop)
    request["inferenceConfig"] = inference

    tool_config = _tool_config(body.get("tools"), body.get("tool_choice"), has_tool_blocks, not thinking)
    if tool_config:
        request["toolConfig"] = tool_config

    request["additionalModelRequestFields"] = {"thinking": {"type": "adaptive" if thinking else "disabled"}}
    return request


def converse_to_openai(response: dict[str, Any], *, model: str) -> dict[str, Any]:
    """Build an OpenAI chat completion response from a Converse response."""
    message = (response.get("output") or {}).get("message") or {}
    texts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in message.get("content") or []:
        if "text" in block:
            texts.append(block["text"])
        elif "toolUse" in block:
            use = block["toolUse"]
            tool_calls.append(
                {
                    "id": use.get("toolUseId") or f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": use.get("name", ""), "arguments": json.dumps(use.get("input") or {})},
                }
            )
        # reasoningContent blocks are kept server-side (see ThinkingStore), not returned.
    finish = _FINISH.get(response.get("stopReason") or "end_turn", "stop")
    if tool_calls and finish == "stop":
        finish = "tool_calls"
    out_message: dict[str, Any] = {"role": "assistant", "content": "".join(texts) if texts or not tool_calls else None}
    if tool_calls:
        out_message["tool_calls"] = tool_calls
    usage = response.get("usage") or {}
    prompt_tokens = int(usage.get("inputTokens") or 0)
    completion_tokens = int(usage.get("outputTokens") or 0)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": out_message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": int(usage.get("totalTokens") or prompt_tokens + completion_tokens),
        },
    }


def reasoning_blocks(response: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Return (reasoningContent blocks, toolUse ids) of a Converse response."""
    content = ((response.get("output") or {}).get("message") or {}).get("content") or []
    reasoning = [b for b in content if "reasoningContent" in b]
    ids = [b["toolUse"]["toolUseId"] for b in content if "toolUse" in b and b["toolUse"].get("toolUseId")]
    return reasoning, ids


def reinsert_reasoning(request: dict[str, Any], lookup: Any) -> None:
    """Put back the reasoning blocks Claude produced before each of its tool calls.

    With thinking on, Claude needs its own reasoning blocks in front of the tool calls it made
    earlier in the conversation. OpenAI clients drop them, so the service keeps them keyed by tool
    call id and `lookup(tool_use_id)` returns them (or None).
    """
    for turn in request["messages"]:
        if turn["role"] != "assistant":
            continue
        first_use = next((b["toolUse"]["toolUseId"] for b in turn["content"] if "toolUse" in b), None)
        if first_use is None:
            continue
        blocks = lookup(first_use)
        if blocks:
            turn["content"] = list(blocks) + turn["content"]
