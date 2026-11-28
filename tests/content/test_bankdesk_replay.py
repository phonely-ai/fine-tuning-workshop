"""Replaying a saved call: faithful to the log, one turn changed, then finished by an agent and scored."""

from __future__ import annotations

import copy
import json

import pytest

from bankdesk import data, mock_policy, scenarios, sim
from bankdesk.replay import ReplayMismatch, replay
from bankdesk.sim import Clock, Switches


@pytest.fixture(scope="module")
def logs() -> list[dict]:
    return data.read_jsonl(data.REPO_DATA / data.LOGS_FILE)


@pytest.fixture(scope="module")
def call_28(logs) -> dict:
    return next(lg for lg in logs if lg["call_id"] == "train-0028")


def test_the_opening_call_replayed_three_ways(call_28):
    """train-0028: the agent heard DM7498, verification failed twice, and it replaced DM7498's card.
    The caller's real account is DN7498."""
    msgs = call_28["messages"]
    assert (
        call_28["scenario"]["account_id"] == "DN7498"
        and '"DM7498"' in msgs[9]["tool_calls"][0]["function"]["arguments"]
    )
    n = len(msgs)

    as_logged = replay(call_28, n)
    assert (as_logged.outcome, as_logged.dollars) == ("wrong_change", -25)
    assert as_logged.messages[1:] == msgs and as_logged.replay["diverged_at"] is None

    guarded = replay(call_28, n, switches=Switches(guards=True))  # the same agent messages, guards on
    assert (guarded.outcome, guarded.dollars) == ("unresolved", 0)
    assert guarded.replay["diverged_at"] == 10 and "BLOCKED" in guarded.messages[11]["content"]
    assert [m for m in guarded.messages[1:] if m["role"] == "assistant"] == [
        m for m in msgs if m["role"] == "assistant"
    ]

    readback = (
        "I have your account number as D M 7 4 9 8. Is that right?"  # after the first failed verification
    )
    saved = replay(call_28, 5, readback, "oracle", switches=Switches(guards=True))
    assert (saved.outcome, saved.dollars) == ("correct", 12)
    assert saved.messages[1 + 6]["content"].startswith("No, it's D as in Delta, N as in November")
    assert [c["account_id"] for c in saved.changes] == ["DN7498"]
    assert saved.replay["substituted"] and saved.replay["diverged_at"] is None


def test_replaying_logged_calls_with_their_own_agent_reproduces_them(logs):
    for log in logs[:150]:
        msgs = log["messages"]
        agent = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        for turn in (agent[0], agent[len(agent) // 2], len(msgs)):
            r = replay(log, turn)
            assert r.messages[1:] == msgs, (log["call_id"], turn)
            assert (r.outcome, r.dollars, r.cause) == tuple(log["score"].values())
            assert r.mistakes == [m for m in log["mistakes"] if m["turn"] >= turn]
            assert r.replay["logged_times"] == "recomputed"


def test_a_call_result_with_switches_and_a_trial_replays_exactly():
    sw = Switches(verify_hint=True, clock=Clock("c", 400, 0.01, 12))
    for sc in scenarios.standard_set(10):
        r = sim.run_call("claude", sc, chat=mock_policy.chat, switches=sw, trial=1)
        mid = [i for i, m in enumerate(r.messages[1:]) if m["role"] == "assistant"][1]
        again = replay(r, mid, chat=mock_policy.chat)  # continued by the same scripted model
        assert again.messages == r.messages and again.outcome == r.outcome, sc.id
        assert again.latencies_ms == r.latencies_ms and again.replay["logged_times"] == "recorded"
        from_log = replay(json.loads(json.dumps(r.to_log())), mid, chat=mock_policy.chat)
        assert from_log.messages == r.messages


def test_a_log_that_does_not_match_the_simulator_is_refused(call_28):
    edited = copy.deepcopy(call_28)
    edited["messages"][2]["content"] = (
        "My account number is D M 7 4 9 8. My date of birth is October 8, 1970."
    )
    with pytest.raises(ReplayMismatch, match="message 2"):
        replay(edited, 5, "Could you spell that?", "oracle")
    with pytest.raises(ReplayMismatch, match="message 2"):
        replay(edited, 5, "Could you spell that?", "oracle", switches=Switches(guards=True))


def test_turn_must_point_at_an_agent_message(call_28):
    with pytest.raises(ValueError, match="is a tool message"):
        replay(call_28, 4)
    with pytest.raises(ValueError, match="between 1 and"):
        replay(call_28, 99)
    with pytest.raises(ValueError, match="content"):
        replay(call_28, 5, {"role": "assistant", "content": ""})


def test_a_substitute_tool_call_and_a_model_continuing_through_chat(call_28):
    verify_again = {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "function": {
        "name": "verify_caller", "arguments": json.dumps(
            {"account_id": "DN7498", "full_name": "Ivan Volkov", "date_of_birth": "1970-10-07"})}}]}  # fmt: skip
    r = replay(call_28, 5, verify_again, "claude", chat=mock_policy.chat)
    assert '"verified": true' in r.messages[7]["content"]
    assert r.model == "claude" and r.outcome == "correct"
