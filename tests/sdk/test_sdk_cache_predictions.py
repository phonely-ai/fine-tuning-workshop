"""The SDK side of the training cache (Job.cached, the "Ready" message, shared runs) and predictions."""

from __future__ import annotations

from typing import Any

import pytest
from sdk_test_helpers import LiveApi
from test_sdk_client import ROWS, run_fake_worker

import workshop as ws
from workshop.jobs import cached_message


def test_identical_training_set_is_ready_at_once(sdk: Any, live_api: LiveApi, capsys: pytest.CaptureFixture) -> None:
    first = sdk.train("hindsight", ROWS, recipe={"lora_rank": 8})
    assert first.cached is False
    worker = run_fake_worker(live_api, steps=2, step_s=0.2)
    assert first.wait(progress=False, poll_s=1) == "07-maria/hindsight"
    worker.join(timeout=10)

    # A tablemate builds the same set with the same settings.
    sdk.configure(token=live_api.mint("07-bob"))
    capsys.readouterr()
    again = sdk.train("mine", ROWS, recipe={"lora_rank": 8})
    assert again.cached is True and again.status() == "succeeded"
    assert again.wait() == "07-bob/mine"
    out = capsys.readouterr().out
    assert out.splitlines() == [cached_message("07-bob/mine")]  # one plain line
    assert cached_message("07-bob/mine") == (
        "Ready at once: this exact training set was already trained (same data and settings), "
        "so 07-bob/mine needed no training.")
    assert "07-bob/mine" in sdk.models()


def test_shared_run_is_described_and_finishes_with_its_own_name(sdk: Any, live_api: LiveApi,
                                                                capsys: pytest.CaptureFixture) -> None:
    first = sdk.train("a", ROWS)
    sdk.configure(token=live_api.mint("08-cy"))
    follower = sdk.train("b", ROWS)
    info = follower.info()
    assert info["shared_run"] is True and info["status"] == "queued" and "sharing" in repr(follower)
    sdk.configure(token=live_api.mint("07-maria"))
    worker = run_fake_worker(live_api, steps=2, step_s=0.2)
    first.wait(progress=False, poll_s=1)
    worker.join(timeout=10)
    sdk.configure(token=live_api.mint("08-cy"))
    capsys.readouterr()
    assert follower.wait(poll_s=1) == "08-cy/b"
    assert "trained once for everyone" in capsys.readouterr().out
    assert follower.cached is False


def test_predict_and_predictions(sdk: Any, live_api: LiveApi) -> None:
    assert sdk.predict("which-agent-wins", "ours")["replaced"] is False
    assert sdk.predict("which-agent-wins", "claude")["replaced"] is True
    sdk.predict("best-dollars-per-call", 4.5)
    sdk.configure(token=live_api.mint("07-bob"))
    sdk.predict("which-agent-wins", "claude")
    sdk.predict("best-dollars-per-call", 5.5)
    dist = sdk.predictions("which-agent-wins")
    assert dist["counts"] == {"claude": 2} and dist["mine"] == "claude"
    assert sdk.predictions("best-dollars-per-call")["mean"] == pytest.approx(5.0)
    assert {q["question"] for q in sdk.predictions()} == {"which-agent-wins", "best-dollars-per-call"}
    with pytest.raises(ws.WorkshopError, match="short text or a number"):
        sdk.predict("which-agent-wins", ["a"])
