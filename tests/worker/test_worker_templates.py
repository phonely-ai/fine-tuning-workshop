"""Smaller base models: CHAT_TEMPLATE_KWARGS and the prompt/completion split with the real chat
templates of Qwen3-0.6B and Qwen3-1.7B (hybrid thinking models) and Qwen3.5-0.8B and -2B.

Only tokenizer files are needed; each test is skipped when they cannot be downloaded.
"""

from __future__ import annotations

import pytest

from workshop_api.config import default_stop_token_ids
from workshop_worker.config import WorkerConfig
from workshop_worker.data import normalize_example, parse_chat_template_kwargs, render_example

THINKING_OFF = {"enable_thinking": False}
QWEN3_HYBRID = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"]
QWEN3_5 = ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B"]
EMPTY_THINK = "<think>\n\n</think>\n\n"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_account",
            "description": "Find a customer's account by its number.",
            "parameters": {
                "type": "object",
                "properties": {"account_id": {"type": "string"}},
                "required": ["account_id"],
            },
        },
    }
]
SYSTEM = {"role": "system", "content": "You are the phone agent of a small bank."}
TOOL_CALL = {"type": "function", "function": {"name": "lookup_account", "arguments": '{"account_id": "4417"}'}}

PLAIN = {
    "prompt": [SYSTEM, {"role": "user", "content": "What are your hours?"}],
    "completion": [{"role": "assistant", "content": "We are open 9 to 5."}],
}
CALL = {
    "prompt": [SYSTEM, {"role": "user", "content": "My account number is 4417."}],
    "completion": [{"role": "assistant", "content": "", "tool_calls": [TOOL_CALL]}],
    "tools": TOOLS,
}
AFTER_TOOL = {
    "prompt": [
        SYSTEM,
        {"role": "user", "content": "Balance on 4417?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", **TOOL_CALL}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"balance": 120.5}'},
    ],
    "completion": [{"role": "assistant", "content": "Your balance is $120.50."}],
    "tools": TOOLS,
}
MULTI_TURN = {
    "prompt": [
        SYSTEM,
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello, how can I help?"},
        {"role": "user", "content": "What are your hours?"},
    ],
    "completion": [{"role": "assistant", "content": "We are open 9 to 5."}],
}

_tokenizers: dict[str, object] = {}


def tokenizer(model: str):
    """The real tokenizer of `model` (tokenizer files only), or skip the test if unavailable."""
    if model not in _tokenizers:
        transformers = pytest.importorskip("transformers")
        try:
            _tokenizers[model] = transformers.AutoTokenizer.from_pretrained(model)
        except Exception as e:  # noqa: BLE001 - offline machine
            pytest.skip(f"cannot load the {model} tokenizer: {e}")
    return _tokenizers[model]


def split(tok, example: dict, kwargs: dict) -> tuple[str, str]:
    """(prompt text, completion text), after checking the masked part is exactly the serving prompt."""
    ex = normalize_example(example)
    r = render_example(tok, ex, None, kwargs)
    first = r.completion_mask.index(1)
    assert all(r.completion_mask[first:]), "completion tokens must be one block at the end"
    # What vLLM renders for this conversation with --default-chat-template-kwargs set the same way.
    served = tok.apply_chat_template(
        ex["prompt"], tools=ex.get("tools"), tokenize=True, return_dict=True, add_generation_prompt=True, **kwargs
    )["input_ids"]
    assert r.input_ids[: len(served)] == list(served) and first == len(served)
    return tok.decode(r.input_ids[:first]), tok.decode(r.input_ids[first:])


# ---------------------------------------------------------------- the setting


def test_parse_chat_template_kwargs():
    assert parse_chat_template_kwargs(None) == {} and parse_chat_template_kwargs("  ") == {}
    assert parse_chat_template_kwargs('{"enable_thinking": false}') == THINKING_OFF
    with pytest.raises(ValueError, match="JSON object"):
        parse_chat_template_kwargs("[1]")
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_chat_template_kwargs("{enable_thinking: false}")


def test_worker_config_reads_the_setting_and_slots(monkeypatch):
    monkeypatch.setenv("API_URL", "http://api:8090")
    monkeypatch.setenv("WORKER_TOKEN", "t")
    cfg = WorkerConfig.from_env()
    assert cfg.chat_template_kwargs == {} and cfg.max_concurrent_jobs == 1 and cfg.min_free_gpu_gb == 12
    monkeypatch.setenv("CHAT_TEMPLATE_KWARGS", '{"enable_thinking": false}')
    monkeypatch.setenv("MAX_CONCURRENT_JOBS", "3")
    monkeypatch.setenv("MIN_FREE_GPU_GB", "6.5")
    cfg = WorkerConfig.from_env()
    assert cfg.chat_template_kwargs == THINKING_OFF and cfg.max_concurrent_jobs == 3 and cfg.min_free_gpu_gb == 6.5
    monkeypatch.setenv("MAX_CONCURRENT_JOBS", "0")
    with pytest.raises(ValueError, match="MAX_CONCURRENT_JOBS"):
        WorkerConfig.from_env()
    monkeypatch.setenv("MAX_CONCURRENT_JOBS", "1")
    monkeypatch.setenv("CHAT_TEMPLATE_KWARGS", "false")
    with pytest.raises(ValueError, match="CHAT_TEMPLATE_KWARGS"):
        WorkerConfig.from_env()


# ---------------------------------------------------------------- Qwen3 hybrid models, thinking off


@pytest.mark.parametrize("model", QWEN3_HYBRID)
def test_qwen3_hybrid_thinking_off_trains_only_the_answer(model):
    tok = tokenizer(model)
    prompt, completion = split(tok, PLAIN, THINKING_OFF)
    # The empty think block is part of the prompt (as vLLM serves it), so it is never trained.
    assert prompt.endswith("<|im_start|>assistant\n" + EMPTY_THINK)
    assert completion == "We are open 9 to 5.<|im_end|>\n"
    _, completion = split(tok, CALL, THINKING_OFF)
    assert completion == (
        '<tool_call>\n{"name": "lookup_account", "arguments": {"account_id": "4417"}}\n</tool_call><|im_end|>\n'
    )
    prompt, completion = split(tok, AFTER_TOOL, THINKING_OFF)
    assert "<tool_response>\n{\"balance\": 120.5}\n</tool_response>" in prompt
    assert completion == "Your balance is $120.50.<|im_end|>\n"
    _, completion = split(tok, MULTI_TURN, THINKING_OFF)
    assert completion == "We are open 9 to 5.<|im_end|>\n"


@pytest.mark.parametrize("model", QWEN3_HYBRID)
def test_qwen3_hybrid_without_the_setting_trains_the_think_block(model):
    """Why the setting matters: by default these models think, and the split moves the empty
    think block into the completion while vLLM would let the model write its own thinking."""
    _, completion = split(tokenizer(model), PLAIN, {})
    assert completion == EMPTY_THINK + "We are open 9 to 5.<|im_end|>\n"


# ---------------------------------------------------------------- Qwen3.5 small models


@pytest.mark.parametrize("model", QWEN3_5)
@pytest.mark.parametrize("kwargs", [THINKING_OFF, {}], ids=["thinking-off", "default"])
def test_qwen3_5_split_and_xml_tool_calls(model, kwargs):
    """The 0.8B and 2B templates do not think unless enable_thinking is true; their tool calls are
    XML (vLLM parser qwen3_coder), not the JSON that the hermes parser reads."""
    tok = tokenizer(model)
    prompt, completion = split(tok, PLAIN, kwargs)
    assert prompt.endswith("<|im_start|>assistant\n" + EMPTY_THINK)
    assert completion == "We are open 9 to 5.<|im_end|>\n"
    _, completion = split(tok, CALL, kwargs)
    assert completion == (
        "<tool_call>\n<function=lookup_account>\n<parameter=account_id>\n4417\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>\n"
    )
    _, completion = split(tok, AFTER_TOOL, kwargs)
    assert completion == "Your balance is $120.50.<|im_end|>\n"
    _, completion = split(tok, MULTI_TURN, kwargs)
    assert completion == "We are open 9 to 5.<|im_end|>\n"


# ---------------------------------------------------------------- tokens that end a turn


@pytest.mark.parametrize("model", ["Qwen/Qwen3-4B-Instruct-2507", *QWEN3_HYBRID, *QWEN3_5])
def test_api_stop_token_ids_match_the_tokenizer(model):
    tok = tokenizer(model)
    ids = tuple(tok.convert_tokens_to_ids(t) for t in ("<|endoftext|>", "<|im_start|>", "<|im_end|>"))
    assert default_stop_token_ids(model) == ids
    assert tok.eos_token_id in ids


def test_api_settings_pick_stop_ids_from_base_model(monkeypatch):
    from workshop_api.config import Settings

    monkeypatch.delenv("VLLM_STOP_TOKEN_IDS", raising=False)
    monkeypatch.setenv("BASE_MODEL", "Qwen/Qwen3.5-2B")
    assert Settings.from_env().vllm_stop_token_ids == (248044, 248045, 248046)
    monkeypatch.setenv("BASE_MODEL", "Qwen/Qwen3-1.7B")
    assert Settings.from_env().vllm_stop_token_ids == (151643, 151644, 151645)
    monkeypatch.setenv("VLLM_STOP_TOKEN_IDS", "7,8")  # an explicit setting always wins
    assert Settings.from_env().vllm_stop_token_ids == (7, 8)


def test_model_time_defaults_follow_the_base_model(monkeypatch):
    from workshop_api.config import MODEL_MS, Settings, default_model_ms

    assert default_model_ms("Qwen/Qwen3-1.7B") == MODEL_MS["qwen3-1.7b"]
    assert default_model_ms("someorg/other") == MODEL_MS["qwen3-4b-instruct-2507"]
    monkeypatch.setenv("BASE_MODEL", "Qwen/Qwen3-0.6B")
    monkeypatch.delenv("VLLM_MODEL_MS_BASE", raising=False)
    monkeypatch.setenv("VLLM_MODEL_MS_ADAPTER", "1,0.001,5")
    s = Settings.from_env()
    assert s.vllm_model_ms_base == MODEL_MS["qwen3-0.6b"][0]
    assert s.vllm_model_ms_adapter == (1.0, 0.001, 5.0)  # an explicit setting wins
    # The smaller model really is faster per generated token than the 4B.
    assert MODEL_MS["qwen3-0.6b"][0][2] < MODEL_MS["qwen3-1.7b"][0][2] < MODEL_MS["qwen3-4b-instruct-2507"][0][2]
