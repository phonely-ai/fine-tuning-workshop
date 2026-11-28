"""OpenAI <-> Bedrock Converse translation."""

from __future__ import annotations

import json

import pytest

from workshop_api.converse import (
    CONVERSATION_START,
    TranslationError,
    converse_to_openai,
    openai_to_converse,
    reasoning_blocks,
    reinsert_reasoning,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_account",
            "description": "Find an account",
            "parameters": {"type": "object", "properties": {"phone": {"type": "string"}}, "required": ["phone"]},
        },
    },
    {"type": "function", "function": {"name": "transfer", "parameters": {"type": "object", "properties": {}}}},
]


def translate(body: dict, *, thinking: bool = False, send_sampling: bool = True) -> dict:
    return openai_to_converse(body, model_id="m", thinking=thinking, send_sampling=send_sampling,
                              default_max_tokens=1000)


def test_system_user_assistant_and_inference_config() -> None:
    req = translate({
        "messages": [
            {"role": "system", "content": "You are a bank agent."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello, how can I help?"},
            {"role": "user", "content": [{"type": "text", "text": "My card"}, {"type": "text", "text": "is lost"}]},
        ],
        "temperature": 0,
        "top_p": 0.9,
        "max_tokens": 77,
        "stop": "###",
    })
    assert req["modelId"] == "m"
    assert req["system"] == [{"text": "You are a bank agent."}]
    assert req["messages"] == [
        {"role": "user", "content": [{"text": "Hi"}]},
        {"role": "assistant", "content": [{"text": "Hello, how can I help?"}]},
        {"role": "user", "content": [{"text": "My card\nis lost"}]},
    ]
    assert req["inferenceConfig"] == {"maxTokens": 77, "temperature": 0.0, "topP": 0.9, "stopSequences": ["###"]}
    assert req["additionalModelRequestFields"] == {"thinking": {"type": "disabled"}}
    assert "toolConfig" not in req


def test_sampling_fields_dropped_by_default_setting_and_with_thinking() -> None:
    body = {"messages": [{"role": "user", "content": "x"}], "temperature": 0, "max_completion_tokens": 5}
    assert translate(body, send_sampling=False)["inferenceConfig"] == {"maxTokens": 5}
    on = translate(body, thinking=True)
    assert on["inferenceConfig"] == {"maxTokens": 5}
    assert on["additionalModelRequestFields"] == {"thinking": {"type": "adaptive"}}


def test_tool_calls_and_tool_results_round_trip() -> None:
    req = translate({
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "My number is 555"},
            {"role": "assistant", "content": "Let me check.", "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "lookup_account", "arguments": json.dumps({"phone": "555"})}},
                {"id": "call_2", "type": "function", "function": {"name": "transfer", "arguments": ""}},
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"found": true}'},
            {"role": "tool", "tool_call_id": "call_2", "content": "ok"},
            {"role": "user", "content": "thanks"},
        ],
        "tools": TOOLS,
        "tool_choice": "auto",
    })
    msgs = req["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"] == [
        {"text": "Let me check."},
        {"toolUse": {"toolUseId": "call_1", "name": "lookup_account", "input": {"phone": "555"}}},
        {"toolUse": {"toolUseId": "call_2", "name": "transfer", "input": {}}},
    ]
    # Both results and the follow-up text share one user turn, results first.
    assert msgs[2]["content"] == [
        {"toolResult": {"toolUseId": "call_1", "content": [{"text": '{"found": true}'}]}},
        {"toolResult": {"toolUseId": "call_2", "content": [{"text": "ok"}]}},
        {"text": "thanks"},
    ]
    tools = req["toolConfig"]["tools"]
    assert tools[0] == {"toolSpec": {"name": "lookup_account", "description": "Find an account",
                                     "inputSchema": {"json": TOOLS[0]["function"]["parameters"]}}}
    assert "description" not in tools[1]["toolSpec"]
    assert "toolChoice" not in req["toolConfig"]


@pytest.mark.parametrize(
    ("choice", "expected"),
    [("required", {"any": {}}), ({"type": "function", "function": {"name": "transfer"}}, {"tool": {"name": "transfer"}})],
)
def test_tool_choice(choice: object, expected: dict) -> None:
    req = translate({"messages": [{"role": "user", "content": "x"}], "tools": TOOLS, "tool_choice": choice})
    assert req["toolConfig"]["toolChoice"] == expected
    # With thinking on, forced tool choice is not allowed by Claude, so it is left to "auto".
    on = translate({"messages": [{"role": "user", "content": "x"}], "tools": TOOLS, "tool_choice": choice},
                   thinking=True)
    assert "toolChoice" not in on["toolConfig"]


def test_tool_choice_none_drops_tools_when_possible() -> None:
    req = translate({"messages": [{"role": "user", "content": "x"}], "tools": TOOLS, "tool_choice": "none"})
    assert "toolConfig" not in req


def test_assistant_first_gets_placeholder_user_turn() -> None:
    req = translate({"messages": [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "Thanks for calling, how can I help?"},
        {"role": "user", "content": "lost card"},
    ]})
    assert req["messages"][0] == {"role": "user", "content": [{"text": CONVERSATION_START}]}
    assert [m["role"] for m in req["messages"]] == ["user", "assistant", "user"]


def test_consecutive_same_role_messages_are_merged() -> None:
    req = translate({"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]})
    assert req["messages"] == [{"role": "user", "content": [{"text": "a"}, {"text": "b"}]}]


@pytest.mark.parametrize(
    "body",
    [
        {"messages": []},
        {"messages": [{"role": "robot", "content": "x"}]},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
        {"messages": [{"role": "tool", "content": "x"}]},
        {"messages": [{"role": "user", "content": "x"},
                      {"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": "{"}}]}],
         "tools": TOOLS},
        {"messages": [{"role": "user", "content": "x"},
                      {"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": "{}"}}]}]},
    ],
)
def test_untranslatable_requests_raise(body: dict) -> None:
    with pytest.raises(TranslationError):
        translate(body)


def test_response_with_text_and_tool_calls() -> None:
    out = converse_to_openai(
        {
            "output": {"message": {"role": "assistant", "content": [
                {"reasoningContent": {"reasoningText": {"text": "hmm", "signature": "s"}}},
                {"text": "Checking."},
                {"toolUse": {"toolUseId": "tooluse_1", "name": "lookup_account", "input": {"phone": "555"}}},
            ]}},
            "stopReason": "tool_use",
            "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
        },
        model="claude",
    )
    choice = out["choices"][0]
    assert out["object"] == "chat.completion" and out["model"] == "claude"
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == "Checking."
    assert choice["message"]["tool_calls"] == [
        {"id": "tooluse_1", "type": "function",
         "function": {"name": "lookup_account", "arguments": json.dumps({"phone": "555"})}}
    ]
    assert out["usage"] == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


@pytest.mark.parametrize(
    ("reason", "finish"),
    [("end_turn", "stop"), ("stop_sequence", "stop"), ("max_tokens", "length"), ("content_filtered", "content_filter")],
)
def test_finish_reasons(reason: str, finish: str) -> None:
    out = converse_to_openai({"output": {"message": {"content": [{"text": "x"}]}}, "stopReason": reason}, model="claude")
    assert out["choices"][0]["finish_reason"] == finish
    assert "tool_calls" not in out["choices"][0]["message"]


def test_tool_only_response_has_null_content() -> None:
    out = converse_to_openai(
        {"output": {"message": {"content": [{"toolUse": {"toolUseId": "t", "name": "f", "input": {}}}]}},
         "stopReason": "tool_use"},
        model="claude",
    )
    assert out["choices"][0]["message"]["content"] is None


def test_reasoning_blocks_are_put_back_before_tool_calls() -> None:
    raw = {"output": {"message": {"content": [
        {"reasoningContent": {"reasoningText": {"text": "think", "signature": "sig"}}},
        {"toolUse": {"toolUseId": "t1", "name": "transfer", "input": {}}},
    ]}}}
    blocks, ids = reasoning_blocks(raw)
    assert ids == ["t1"] and len(blocks) == 1
    req = translate({"messages": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "transfer", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "done"},
    ], "tools": TOOLS}, thinking=True)
    reinsert_reasoning(req, {"t1": blocks}.get)
    assert req["messages"][1]["content"][0] == blocks[0]
    assert "toolUse" in req["messages"][1]["content"][1]
