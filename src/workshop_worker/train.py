"""One LoRA training run: `python -m workshop_worker.train --job job.json --data data.jsonl --out DIR`.

Runs in its own process (the agent starts it), so every byte of GPU memory it used is returned
when it exits. It writes JSON lines on stdout that the agent reads:

    {"event": "log", "message": "..."}
    {"event": "progress", "step": 3, "total_steps": 38, "loss": 1.23, "epoch": 0.08}
    {"event": "done", "metrics": {...}}
    {"event": "error", "error": "plain-English reason"}

Anything else on stdout/stderr (library warnings) is kept by the agent as log lines.

TRAINER=real (default): TRL 1.19 SFTTrainer + PEFT 0.22 LoRA on BASE_MODEL, bf16, gradient
checkpointing, all linear layers, loss on the completion only. TRAINER=mock: no GPU, no torch;
checks the data, sleeps a few seconds with fake progress and writes a tiny fake adapter.

Exit status: 0 success, 1 unexpected error, 2 bad data or recipe, 3 timeout, 4 not enough GPU memory.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

from .data import DataError, load_examples, parse_chat_template_kwargs, render_example, resolve_recipe

GIB = 1024**3
SAVE_MARGIN_S = 20.0  # stop training this long before the deadline, to leave time to save


class TrainError(RuntimeError):
    """Training could not run or finish; the message is shown to the attendee."""

    exit_code = 1


class TrainTimeout(TrainError):
    """The wall-clock limit was reached."""

    exit_code = 3


class GpuMemoryError(TrainError):
    """Not enough free GPU memory to start, or the GPU ran out during training."""

    exit_code = 4


def template_kwargs_from_env() -> dict[str, Any]:
    """CHAT_TEMPLATE_KWARGS from the environment (the same setting vLLM serves with)."""
    try:
        return parse_chat_template_kwargs(os.environ.get("CHAT_TEMPLATE_KWARGS"))
    except ValueError as e:
        raise TrainError(f"the worker is misconfigured: {e}") from None


def emit(event: str, **fields: Any) -> None:
    """Write one JSON event line on stdout (the agent's channel)."""
    sys.stdout.write(json.dumps({"event": event, **fields}, default=str) + "\n")
    sys.stdout.flush()


def say(message: str) -> None:
    """A plain-English log line for the attendee's job log."""
    emit("log", message=message)


def micro_batch_size(batch_size: int, max_seq_len: int, budget_tokens: int) -> int:
    """Per-step batch that fits the token budget; gradient accumulation makes up the rest.

    Returns the largest divisor of `batch_size` with micro * max_seq_len <= budget_tokens, so
    micro * accumulation == batch_size exactly and the recipe's batch size is honoured.
    """
    limit = max(1, budget_tokens // max(1, max_seq_len))
    return max(d for d in range(1, batch_size + 1) if batch_size % d == 0 and d <= limit)


def planned_steps(n_examples: int, batch_size: int, epochs: int, max_steps: int) -> int:
    """Optimizer steps the run will take (max_steps 0 means no cap)."""
    steps = epochs * math.ceil(n_examples / batch_size)
    return min(steps, max_steps) if max_steps > 0 else steps


def adapter_config(base_model: str, recipe: dict[str, Any]) -> dict[str, Any]:
    """A minimal PEFT LoRA adapter_config.json (used by the mock trainer)."""
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": recipe["lora_rank"],
        "lora_alpha": recipe["lora_alpha"],
        "lora_dropout": 0.05,
        "bias": "none",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "inference_mode": True,
    }


def write_empty_safetensors(path: Path, metadata: dict[str, str]) -> None:
    """A valid safetensors file with no tensors (8-byte header length + JSON header)."""
    header = json.dumps({"__metadata__": metadata}, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header)


def fix_adapter_config(out: Path, base_model: str) -> None:
    """Make adapter_config.json name the hub id of the base model (vLLM checks it), never a path."""
    path = out / "adapter_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["base_model_name_or_path"] = base_model
    config["inference_mode"] = True
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------------------------
# Mock trainer
# --------------------------------------------------------------------------------------------


def mock_behaviour(examples: list[dict], init_adapter: Path, start_id: str | None) -> dict | None:
    """Dev mode only: how the scripted model behaves after this continued training.

    The mock LLM has no weights to change, so the workshop task's scripted agent works out what a
    model starting from `init_adapter` would learn from these examples
    (``bankdesk.mock_policy.learned_profile``). The result goes into the fake adapter's
    adapter_config.json as ``mock_profile``, where the mock LLM reads it. None when the workshop
    task is not installed (the worker itself never needs it).
    """
    try:
        from bankdesk import mock_policy  # optional: the workshop task, installed in dev and tests
    except ImportError:
        return None
    try:
        start = json.loads((init_adapter / "adapter_config.json").read_text(encoding="utf-8")).get("mock_profile")
        return mock_policy.learned_profile(examples, start=start, start_id=start_id)
    except Exception as e:  # noqa: BLE001 - a dev-only nicety must never fail a run
        say(f"mock trainer: could not work out the scripted model's behaviour ({type(e).__name__}: {e})")
        return None


def run_mock(
    examples: list[dict], recipe: dict[str, Any], base_model: str, out: Path, deadline: float,
    init_adapter: Path | None = None, start_id: str | None = None,
) -> dict:
    """Fake training for dev mode and tests: progress lines, a short sleep and a tiny adapter.

    Continued training (`init_adapter`) also records the scripted model's new behaviour
    (:func:`mock_behaviour`) in the adapter's config, so dev mode reacts to the data people build.
    """
    seconds = float(os.environ.get("MOCK_TRAIN_SECONDS", "3"))
    template_kwargs_from_env()  # a bad setting fails here too, as it would on a GPU
    if init_adapter is not None:
        say(f"mock trainer: continuing from the adapter in {init_adapter}")
    total = max(1, planned_steps(len(examples), recipe["batch_size"], recipe["epochs"], recipe["max_steps"]))
    say(f"mock trainer: {len(examples)} examples, {total} steps, about {seconds:g} s")
    if os.environ.get("MOCK_TRAIN_FAIL"):
        raise TrainError("mock failure requested (MOCK_TRAIN_FAIL is set)")
    updates = min(total, 20)
    started = time.monotonic()
    emit("progress", step=0, total_steps=total, loss=None, epoch=0.0)
    for i in range(1, updates + 1):
        until = time.monotonic() + seconds / updates
        while time.monotonic() < until:  # short naps, so the deadline is noticed promptly
            time.sleep(min(0.05, max(0.0, until - time.monotonic())))
            if time.monotonic() > deadline:
                raise TrainTimeout(
                    f"training did not finish within the time limit (reached step {i - 1} of {total})"
                )
        step = round(i * total / updates)
        loss = round(0.4 + 1.6 * math.exp(-3.0 * i / updates), 4)
        emit(
            "progress",
            step=step,
            total_steps=total,
            loss=loss,
            epoch=round(recipe["epochs"] * step / total, 3),
        )
    out.mkdir(parents=True, exist_ok=True)
    config = adapter_config(base_model, recipe)
    if init_adapter is not None:
        profile = mock_behaviour(examples, init_adapter, start_id)
        if profile is not None:
            config["mock_profile"] = profile
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2))
    if not os.environ.get("MOCK_TRAIN_NO_WEIGHTS"):  # test hook: a trainer that "succeeds" without weights
        write_empty_safetensors(out / "adapter_model.safetensors", {"format": "pt", "mock": "true"})
    return {
        "train_loss": loss,
        "steps": total,
        "examples": len(examples),
        "train_runtime": round(time.monotonic() - started, 2),
        "mock": True,
    }


# --------------------------------------------------------------------------------------------
# Real trainer (TRL 1.19 + PEFT 0.22 + transformers 5.22; imported only here)
# --------------------------------------------------------------------------------------------


def run_real(
    examples: list[dict], recipe: dict[str, Any], base_model: str, out: Path, deadline: float,
    init_adapter: Path | None = None,
) -> dict:
    """LoRA SFT with TRL's SFTTrainer; returns training metrics.

    With ``init_adapter`` (a PEFT adapter directory for the same base model), training continues
    from that adapter's weights instead of a new adapter; its rank and alpha are kept.
    """
    import torch

    if not torch.cuda.is_available():
        raise TrainError("no CUDA GPU is visible to the trainer")
    free, total = torch.cuda.mem_get_info()
    need_gb = float(os.environ.get("TRAIN_MIN_FREE_GPU_GB", "12"))
    if free / GIB < need_gb:
        raise GpuMemoryError(
            f"only {free / GIB:.1f} GB of the GPU's {total / GIB:.1f} GB is free and training needs about "
            f"{need_gb:g} GB; the worker is busy, try again in a minute"
        )

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    max_len = recipe["max_seq_len"]
    template_kwargs = template_kwargs_from_env()
    extra = f" ({json.dumps(template_kwargs)})" if template_kwargs else ""
    say(f"tokenizing {len(examples)} examples with the {base_model} chat template{extra}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    rendered = [render_example(tokenizer, ex, max_len, template_kwargs) for ex in examples]
    kept = [r for r in rendered if r is not None]
    dropped = len(rendered) - len(kept)
    truncated = sum(1 for r in kept if r.truncated)
    if not kept:
        raise DataError(f"every example's prompt is longer than max_seq_len={max_len} tokens")
    if dropped or truncated:
        say(f"{dropped} example(s) dropped (prompt longer than {max_len} tokens), {truncated} truncated")
    lengths = sorted(len(r.input_ids) for r in kept)
    say(f"{len(kept)} examples, tokens per example: median {lengths[len(lengths) // 2]}, max {lengths[-1]}")
    dataset = Dataset.from_dict(
        {"input_ids": [r.input_ids for r in kept], "completion_mask": [r.completion_mask for r in kept]}
    )

    batch = recipe["batch_size"]
    micro = micro_batch_size(batch, max_len, int(os.environ.get("TRAIN_MICRO_BATCH_TOKENS", "8192")))
    say(f"loading {base_model} in bf16")
    model = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    )
    model.config.use_cache = False

    args = SFTConfig(
        output_dir=str(out / ".trainer"),
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=batch // micro,
        num_train_epochs=recipe["epochs"],
        max_steps=recipe["max_steps"] if recipe["max_steps"] > 0 else -1,
        learning_rate=recipe["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # a float below 1 is a ratio of the total steps in transformers 5
        weight_decay=0.0,
        max_grad_norm=1.0,
        optim="adamw_torch_fused",
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        seed=recipe["seed"],
        data_seed=recipe["seed"],
        max_length=max_len,
        completion_only_loss=True,
        packing=False,
        dataloader_num_workers=0,
    )
    peft_config: LoraConfig | None = LoraConfig(
        r=recipe["lora_rank"],
        lora_alpha=recipe["lora_alpha"],
        lora_dropout=0.05,
        bias="none",
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    if init_adapter is not None:
        from peft import PeftModel

        say(f"continuing from the adapter in {init_adapter}")
        model.enable_input_require_grads()  # gradient checkpointing with frozen base weights needs this
        model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
        peft_config = None

    class Progress(TrainerCallback):
        """Progress lines for the agent, and the wall-clock limit."""

        def __init__(self) -> None:
            self.timed_out = False
            self.reached = (0, 0)
            self.num_tokens = 0.0

        def on_train_begin(self, args, state, control, **kwargs):
            emit("progress", step=0, total_steps=state.max_steps, loss=None, epoch=0.0)

        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = logs or {}
            if "num_tokens" in logs:
                self.num_tokens = float(logs["num_tokens"])
            if "loss" in logs:
                emit(
                    "progress",
                    step=state.global_step,
                    total_steps=state.max_steps,
                    loss=round(float(logs["loss"]), 4),
                    epoch=round(float(state.epoch or 0), 3),
                )

        def on_step_end(self, args, state, control, **kwargs):
            if time.monotonic() > deadline:
                self.timed_out = True
                self.reached = (state.global_step, state.max_steps)
                control.should_training_stop = True

    progress = Progress()
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[progress],
    )
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    rank = recipe["lora_rank"] if init_adapter is None else trainer.model.peft_config["default"].r
    say(
        f"training: {len(kept)} examples, batch {batch} ({micro} x {batch // micro} accumulation), "
        f"rank {rank}, {trainable / 1e6:.1f}M trainable parameters"
    )
    torch.cuda.reset_peak_memory_stats()
    try:
        result = trainer.train()
    except torch.cuda.OutOfMemoryError:
        raise GpuMemoryError(
            f"the GPU ran out of memory during training (batch_size {batch}, max_seq_len {max_len}); "
            "try a smaller max_seq_len or batch_size"
        ) from None
    if progress.timed_out:
        step, total_steps = progress.reached
        raise TrainTimeout(
            f"training did not finish within the time limit (reached step {step} of {total_steps}); "
            "use fewer examples, fewer epochs or a max_steps cap"
        )
    say("saving the adapter")
    out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(out), save_embedding_layers=False)
    fix_adapter_config(out, base_model)
    for extra in ("README.md",):
        (out / extra).unlink(missing_ok=True)
    m = result.metrics
    runtime = float(m.get("train_runtime") or 0.0)
    return {
        "train_loss": round(float(m.get("train_loss") or 0.0), 4),
        "steps": int(result.global_step),
        "examples": len(kept),
        "examples_dropped": dropped,
        "examples_truncated": truncated,
        "train_runtime": round(runtime, 1),
        "train_tokens": int(progress.num_tokens),
        "tokens_per_s": round(progress.num_tokens / runtime, 1) if runtime else None,
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / GIB, 2),
        "micro_batch": micro,
        "trainable_params": trainable,
    }


# --------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run one training job; returns the exit status."""
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--job", required=True, help="job JSON (as claimed from the API)")
    parser.add_argument("--data", required=True, help="training data, JSONL")
    parser.add_argument("--out", required=True, help="output directory for the adapter")
    parser.add_argument(
        "--init-adapter", default="",
        help="continue training this adapter directory (same base model) instead of starting a new adapter",
    )
    args = parser.parse_args(argv)
    mode = os.environ.get("TRAINER", "real").strip().lower() or "real"
    try:
        job = json.loads(Path(args.job).read_text(encoding="utf-8"))
        base_model = job.get("base_model") or os.environ.get("BASE_MODEL") or "Qwen/Qwen3-4B-Instruct-2507"
        timeout_s = float(job.get("timeout_s") or os.environ.get("JOB_TIMEOUT_S") or 900)
        deadline = started + timeout_s - min(SAVE_MARGIN_S, timeout_s / 4)
        recipe, notes = resolve_recipe(job.get("recipe"))
        for note in notes:
            say(note)
        examples = load_examples(args.data)
        say(f"loaded {len(examples)} examples; recipe {json.dumps(recipe)}")
        init_adapter = Path(args.init_adapter) if args.init_adapter else None
        if init_adapter is not None and not (init_adapter / "adapter_config.json").is_file():
            raise DataError(f"--init-adapter {init_adapter} is not an adapter directory (no adapter_config.json)")
        if mode == "mock":
            start_id = (job.get("recipe") or {}).get("init_adapter")
            metrics = run_mock(examples, recipe, base_model, Path(args.out), deadline, init_adapter=init_adapter,
                               start_id=start_id if isinstance(start_id, str) else None)
        else:
            metrics = run_real(examples, recipe, base_model, Path(args.out), deadline, init_adapter=init_adapter)
    except DataError as e:
        emit("error", error=str(e))
        return 2
    except TrainError as e:
        emit("error", error=str(e))
        return e.exit_code
    except Exception as e:  # noqa: BLE001 - the message goes to the attendee; the traceback to the log
        import traceback

        traceback.print_exc(file=sys.stdout)
        emit("error", error=f"training crashed: {type(e).__name__}: {str(e)[:300]}")
        return 1
    metrics["wall_s"] = round(time.monotonic() - started, 1)
    emit("done", metrics=metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
