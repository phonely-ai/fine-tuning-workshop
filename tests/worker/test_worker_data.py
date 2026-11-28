"""Training data validation, recipe caps, and rendering with the real Qwen3-4B-Instruct-2507 chat template."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from workshop_worker.data import DataError, load_examples, normalize_example, render_example, resolve_recipe
from workshop_worker.train import micro_batch_size, planned_steps
from workshop_worker.vllm import parse_metrics

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"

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


# ---------------------------------------------------------------- recipe


def test_recipe_defaults_follow_spec():
    recipe, notes = resolve_recipe({})
    assert recipe == {
        "lora_rank": 16,
        "lora_alpha": 32,
        "learning_rate": 2e-4,
        "epochs": 1,
        "max_steps": 0,
        "max_seq_len": 2048,
        "batch_size": 8,
        "seed": 0,
    }
    assert notes == []


def test_recipe_is_clamped_to_caps_with_notes():
    recipe, notes = resolve_recipe(
        {
            "lora_rank": 128,
            "epochs": 9,
            "max_steps": 1000,
            "max_seq_len": 9000,
            "batch_size": 0,
            "learning_rate": 1.0,
            "lora_alpha": 8,
        }
    )
    assert recipe["lora_rank"] == 64 and recipe["epochs"] == 3 and recipe["max_steps"] == 400
    assert recipe["max_seq_len"] == 4096 and recipe["batch_size"] == 1 and recipe["learning_rate"] == 1e-3
    assert recipe["lora_alpha"] == 8
    assert len(notes) == 6


def test_recipe_rejects_non_numbers():
    with pytest.raises(DataError, match="lora_rank"):
        resolve_recipe({"lora_rank": "big"})


def test_micro_batch_divides_batch_and_fits_budget():
    assert micro_batch_size(8, 2048, 8192) == 4
    assert micro_batch_size(8, 4096, 8192) == 2
    assert micro_batch_size(6, 2048, 8192) == 3
    assert micro_batch_size(7, 2048, 8192) == 1
    assert micro_batch_size(32, 512, 8192) == 16
    assert planned_steps(300, 8, 1, 0) == 38
    assert planned_steps(300, 8, 3, 100) == 100


# ---------------------------------------------------------------- validation


def write_jsonl(path: Path, records: list) -> Path:
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in records) + "\n")
    return path


def test_load_examples_reports_bad_lines_with_numbers(tmp_path: Path):
    good = {
        "prompt": [{"role": "user", "content": "hi"}],
        "completion": [{"role": "assistant", "content": "yo"}],
    }
    path = write_jsonl(
        tmp_path / "d.jsonl",
        [
            good,
            "not json",
            {"prompt": [{"role": "user", "content": "hi"}], "completion": [{"role": "user", "content": "x"}]},
            {"prompt": [], "completion": [{"role": "assistant", "content": "x"}]},
        ],
    )
    with pytest.raises(DataError) as e:
        load_examples(path)
    msg = str(e.value)
    assert "line 2: not valid JSON" in msg and "line 3" in msg and "line 4" in msg


def test_load_examples_limits_count(tmp_path: Path):
    good = {
        "prompt": [{"role": "user", "content": "hi"}],
        "completion": [{"role": "assistant", "content": "yo"}],
    }
    path = write_jsonl(tmp_path / "d.jsonl", [good] * 4)
    assert len(load_examples(path)) == 4
    with pytest.raises(DataError, match="more than 3"):
        load_examples(path, max_examples=3)


def test_normalize_parses_string_arguments_and_text_parts():
    ex = normalize_example(
        {
            "prompt": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "acct "}, {"type": "text", "text": "9"}],
                }
            ],
            "completion": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "lookup_account", "arguments": '{"account_id":"9"}'},
                        }
                    ],
                }
            ],
            "tools": TOOLS,
        }
    )
    assert ex["prompt"][0]["content"] == "acct 9"
    call = ex["completion"][0]["tool_calls"][0]
    assert call["function"] == {"name": "lookup_account", "arguments": {"account_id": "9"}}
    assert ex["completion"][0]["content"] == ""


@pytest.mark.parametrize(
    "bad, fragment",
    [
        ({"prompt": [{"role": "user", "content": "x"}]}, "completion"),
        (
            {
                "prompt": [{"role": "robot", "content": "x"}],
                "completion": [{"role": "assistant", "content": "y"}],
            },
            "role",
        ),
        (
            {
                "prompt": [{"role": "user", "content": "x"}],
                "completion": [
                    {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{oops"}}]}
                ],
            },
            "not valid JSON",
        ),
        ({"prompt": [{"role": "user", "content": "x"}], "completion": [{"role": "assistant"}]}, "no content"),
        (
            {
                "prompt": [{"role": "user", "content": "x"}, {"role": "system", "content": "late"}],
                "completion": [{"role": "assistant", "content": "y"}],
            },
            "first prompt message",
        ),
        (
            {
                "prompt": [{"role": "user", "content": "x"}],
                "completion": [{"role": "assistant", "content": "y"}],
                "tools": "lookup",
            },
            "tools",
        ),
    ],
)
def test_normalize_rejects_bad_records(bad, fragment):
    with pytest.raises(DataError, match=fragment):
        normalize_example(bad)


def test_parse_vllm_metrics():
    text = (
        "# HELP vllm:num_requests_running Number of requests\n"
        'vllm:num_requests_running{engine="0",model_name="base"} 5.0\n'
        'vllm:num_requests_waiting{engine="0",model_name="base"} 2.0\n'
        'vllm:lora_requests_info{max_lora="8",running_lora_adapters="a/x",waiting_lora_adapters=""} 1.7e9\n'
        'vllm:lora_requests_info{max_lora="8",running_lora_adapters="07-maria/h,shared/s",'
        'waiting_lora_adapters="07-ann/z"} 1.8e9\n'
    )
    load = parse_metrics(text)
    assert load.inflight == 7
    assert load.active_adapters == {"07-maria/h", "shared/s", "07-ann/z"}


# ---------------------------------------------------------------- rendering with the real template


@pytest.fixture(scope="module")
def tokenizer():
    """The real Qwen3-4B-Instruct-2507 tokenizer (tokenizer files only; skipped if unavailable)."""
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(BASE_MODEL)
    except Exception as e:  # noqa: BLE001 - offline machine
        pytest.skip(f"cannot load the {BASE_MODEL} tokenizer: {e}")


def split(tokenizer, rendered):
    """(prompt text, completion text) from a rendered example."""
    first = rendered.completion_mask.index(1)
    assert all(rendered.completion_mask[first:]), "completion tokens must be one contiguous block at the end"
    return tokenizer.decode(rendered.input_ids[:first]), tokenizer.decode(rendered.input_ids[first:])


def test_render_plain_answer(tokenizer):
    ex = normalize_example(
        {
            "prompt": [SYSTEM, {"role": "user", "content": "What are your hours?"}],
            "completion": [{"role": "assistant", "content": "We are open 9 to 5."}],
        }
    )
    prompt, completion = split(tokenizer, render_example(tokenizer, ex))
    assert prompt.endswith("<|im_start|>user\nWhat are your hours?<|im_end|>\n<|im_start|>assistant\n")
    assert prompt.startswith("<|im_start|>system\nYou are the phone agent of a small bank.<|im_end|>\n")
    assert completion == "We are open 9 to 5.<|im_end|>\n"


def test_render_tool_call_with_tools(tokenizer):
    ex = normalize_example(
        {
            "prompt": [SYSTEM, {"role": "user", "content": "My account number is 4417."}],
            "completion": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "lookup_account", "arguments": '{"account_id": "4417"}'},
                        }
                    ],
                }
            ],
            "tools": TOOLS,
        }
    )
    r = render_example(tokenizer, ex)
    prompt, completion = split(tokenizer, r)
    assert "# Tools" in prompt and '"name": "lookup_account"' in prompt  # tools rendered into the system turn
    assert prompt.endswith("<|im_start|>assistant\n")
    assert completion == (
        '<tool_call>\n{"name": "lookup_account", "arguments": {"account_id": "4417"}}\n</tool_call><|im_end|>\n'
    )
    # The masked-out part is exactly what the model sees at inference (prompt + generation prompt).
    gen = tokenizer.apply_chat_template(
        ex["prompt"], tools=TOOLS, tokenize=True, return_dict=True, add_generation_prompt=True
    )["input_ids"]
    assert r.input_ids[: len(gen)] == list(gen) and r.completion_mask.index(1) == len(gen)


def test_render_answer_after_tool_result(tokenizer):
    ex = normalize_example(
        {
            "prompt": [
                SYSTEM,
                {"role": "user", "content": "Balance on 4417?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "lookup_account", "arguments": {"account_id": "4417"}},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": '{"balance": 120.5}'},
            ],
            "completion": [{"role": "assistant", "content": "Your balance is $120.50."}],
            "tools": TOOLS,
        }
    )
    prompt, completion = split(tokenizer, render_example(tokenizer, ex))
    assert (
        '<tool_response>\n{"balance": 120.5}\n</tool_response><|im_end|>\n<|im_start|>assistant\n' in prompt
    )
    assert completion == "Your balance is $120.50.<|im_end|>\n"


def test_render_text_and_tool_call_together(tokenizer):
    ex = normalize_example(
        {
            "prompt": [{"role": "user", "content": "Check 12"}],
            "completion": [
                {
                    "role": "assistant",
                    "content": "Let me check.",
                    "tool_calls": [
                        {"function": {"name": "lookup_account", "arguments": {"account_id": "12"}}}
                    ],
                }
            ],
            "tools": TOOLS,
        }
    )
    _, completion = split(tokenizer, render_example(tokenizer, ex))
    assert completion == (
        'Let me check.\n<tool_call>\n{"name": "lookup_account", "arguments": {"account_id": "12"}}\n'
        "</tool_call><|im_end|>\n"
    )


def test_render_truncation_keeps_start_and_drops_prompt_only_examples(tokenizer):
    ex = normalize_example(
        {
            "prompt": [{"role": "user", "content": "word " * 300}],
            "completion": [{"role": "assistant", "content": "ok " * 50}],
        }
    )
    full = render_example(tokenizer, ex)
    n_prompt = full.completion_mask.index(1)
    cut = render_example(tokenizer, ex, max_seq_len=n_prompt + 5)
    assert cut.truncated and len(cut.input_ids) == n_prompt + 5 and sum(cut.completion_mask) == 5
    assert render_example(tokenizer, ex, max_seq_len=n_prompt - 10) is None


# ---------------------------------------------------------------- config and API errors


def test_config_vllm_host_and_verify_defaults(monkeypatch):
    from workshop_worker.config import WorkerConfig

    monkeypatch.setenv("API_URL", "http://127.0.0.1:8090")
    monkeypatch.setenv("WORKER_TOKEN", "t")
    for name in (
        "VLLM_HOST",
        "VLLM_PORT",
        "VLLM_URL",
        "VLLM_PUBLIC_URL",
        "VERIFY_ADAPTER",
        "TRAINER",
        "CLAIM_REQUIRES_VLLM",
    ):
        monkeypatch.delenv(name, raising=False)
    cfg = WorkerConfig.from_env()
    assert cfg.vllm_host == "0.0.0.0" and cfg.verify_adapter and cfg.claim_requires_vllm
    assert cfg.vllm_url == "http://127.0.0.1:8000"
    monkeypatch.setenv("VLLM_PORT", "8100")
    assert WorkerConfig.from_env().vllm_url == "http://127.0.0.1:8100"
    monkeypatch.delenv("VLLM_PORT")
    monkeypatch.setenv("VLLM_HOST", "127.0.0.1")  # single-machine mode
    assert WorkerConfig.from_env().public_vllm_url() == "http://127.0.0.1:8000"
    monkeypatch.setenv("VLLM_PUBLIC_URL", "http://hub.internal:18000")
    assert WorkerConfig.from_env().public_vllm_url() == "http://hub.internal:18000"
    monkeypatch.setenv("TRAINER", "mock")
    assert not WorkerConfig.from_env().verify_adapter
    monkeypatch.setenv("VERIFY_ADAPTER", "1")
    assert WorkerConfig.from_env().verify_adapter


async def test_api_client_maps_409_stale_attempt():
    import httpx

    from workshop_worker.api import ApiClient, JobGone, StaleAttempt

    def handler(request: httpx.Request) -> httpx.Response:
        code = "stale_attempt" if "stale" in request.url.path else "conflict"
        return httpx.Response(409, json={"error": {"code": code, "message": "x"}})

    api = ApiClient("http://api.test", "t", transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(StaleAttempt):
            await api.progress("job-stale", {})
        with pytest.raises(StaleAttempt):
            await api.fail("job-stale", "e", [], "gpu-1", 2)
        with pytest.raises(JobGone) as e:
            await api.progress("job-other", {})
        assert not isinstance(e.value, StaleAttempt)
    finally:
        await api.aclose()
