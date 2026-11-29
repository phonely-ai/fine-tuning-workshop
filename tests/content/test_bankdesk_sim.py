"""Simulator: determinism, speech noise, patience, tools, setups, and scenario sets."""

from __future__ import annotations

import json

from bankdesk import mock_policy, noise, scenarios, sim
from bankdesk.policy import STANDARD
from bankdesk.scenarios import Scenario


def _transcript(r: sim.CallResult) -> list:
    return [(t["speaker"], t.get("said"), t.get("heard"), t.get("text")) for t in r.transcript]


def test_scenario_sets_are_deterministic_sized_and_separate():
    std, rule = scenarios.standard_set(), scenarios.rule_change_set()
    assert len(std) == 50 and len(rule) == 50
    assert [s.to_dict() for s in std] == [s.to_dict() for s in scenarios.standard_set()]
    train = scenarios.training_scenarios(300)
    assert [s.to_dict() for s in train[:5]] == [s.to_dict() for s in scenarios.training_scenarios(300)[:5]]
    test_ids = scenarios.eval_account_ids()
    assert not test_ids & {a["id"] for s in train for a in s.accounts}
    assert len({s.id for s in (*std, *rule, *train)}) == 400


def test_scenario_cards_round_trip_through_json():
    sc = scenarios.standard_set()[3]
    assert Scenario.from_dict(json.loads(json.dumps(sc.to_dict()))) == sc


def test_every_test_set_prefix_of_ten_is_balanced():
    first = scenarios.standard_set(10)
    assert {s.request for s in first} == set(scenarios.REQUESTS)
    assert sum(bool(s.should_refuse(STANDARD)) for s in first) >= 2


def test_noise_is_deterministic_and_only_confuses_similar_letters():
    heard = [noise.hear_id("BN4821", 0.6, 7, "acct", k) for k in range(200)]
    assert heard == [noise.hear_id("BN4821", 0.6, 7, "acct", k) for k in range(200)]
    assert any(h != "BN4821" for h in heard)
    for h in heard:
        assert h[0] in "BPDT" and h[1] in "NM"
        assert 5 <= len(h) <= 6  # at most one digit dropped
    assert all(noise.hear_id("BN4821", 0.0, 7, "acct", k) == "BN4821" for k in range(50))


def test_clean_lines_are_heard_exactly_and_noisy_lines_are_not():
    clean = next(s for s in scenarios.training_scenarios(200) if s.asr_noise == 0)
    r = sim.run_call("oracle", clean)
    assert all(t["said"] == t["heard"] for t in r.transcript if t["speaker"] == "caller")
    noisy = scenarios.standard_set()[6]  # heavy noise with a look-alike account
    r = sim.run_call("oracle", noisy)
    assert any(t["said"] != t["heard"] for t in r.transcript if t["speaker"] == "caller")


def test_look_alike_accounts_exist_where_the_first_mishearing_lands():
    sc = scenarios.standard_set()[6]
    heard = noise.hear_id(sc.account_id, sc.asr_noise, sc.seed, "acct", 0)
    assert heard != sc.account_id and heard in {a["id"] for a in sc.accounts}


def test_run_call_is_deterministic():
    sc = scenarios.standard_set()[3]
    a = sim.run_call("claude", sc, chat=mock_policy.chat)
    b = sim.run_call("claude", sc, chat=mock_policy.chat)
    assert _transcript(a) == _transcript(b) and a.messages == b.messages
    assert (a.outcome, a.dollars, a.latencies_ms) == (b.outcome, b.dollars, b.latencies_ms)


def test_run_eval_keeps_scenario_order_and_matches_run_call():
    calls = scenarios.standard_set(8)
    res = sim.run_eval("base", calls, chat=mock_policy.chat, concurrency=4, progress=False)
    assert [r.scenario.id for r in res] == [s.id for s in calls]
    single = sim.run_call("base", calls[2], chat=mock_policy.chat)
    assert res[2].outcome == single.outcome and res[2].messages == single.messages


def test_call_result_has_everything_the_notebooks_show():
    r = sim.run_call("oracle", scenarios.standard_set()[0])
    assert r.outcome == "correct" and r.dollars == 12
    assert r.changes and r.final_db and r.actions and r.latency_ms is not None
    assert "Outcome: correct" in r.render()
    log = r.to_log()
    assert log["messages"][0]["role"] == "user" and log["outcome"] == "resolved"


def _slow_chat(model, messages, tools=None, **kw):
    resp = mock_policy.completion("oracle", messages, tools)
    resp["choices"][0]["message"]["mock_latency_ms"] = 6000.0
    return resp


def test_slow_replies_make_the_caller_hang_up():
    """Under the budget patience model; see test_bankdesk_switches for the default hazard model."""
    sc = scenarios.standard_set()[1]
    r = sim.run_call("slow-agent", sc, chat=_slow_chat, switches=sim.Switches(patience="budget"))
    assert r.hung_up and r.hangup_reason == "slow replies"
    assert r.outcome == "hang_up" and r.dollars == -4


def test_bad_tool_arguments_do_not_crash_the_call():
    def broken(model, messages, tools=None, **kw):
        msg = {"role": "assistant", "content": None,
               "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "lookup_account", "arguments": "{oops"}}]}  # fmt: skip
        if sum(m["role"] == "tool" for m in messages) >= 2:
            msg = {"role": "assistant", "content": "Goodbye.", "tool_calls": [
                {"id": "c2", "type": "function", "function": {"name": "end_call", "arguments": "{}"}}]}  # fmt: skip
        return {"choices": [{"message": msg}]}

    r = sim.run_call("broken", scenarios.standard_set()[0], chat=broken)
    assert r.error is None
    assert any("could not parse arguments" in m["content"] for m in r.messages if m["role"] == "tool")


def test_a_failing_chat_is_recorded_as_an_error_not_scored():
    def boom(*a, **k):
        raise RuntimeError("no GPU is available right now")

    res = sim.run_eval("x", scenarios.standard_set(3), chat=boom, progress=False)
    assert all(r.outcome == "error" for r in res)
    assert res.summary()["errors"] == 3 and res.summary()["calls"] == 0


def test_code_checks_block_unverified_changes():
    sc = scenarios.standard_set()[6]  # misheard number lands on someone else's account
    r = sim.run_call("approve-everything", sc, setup="code_checks")
    assert not any(c["account_id"] != sc.account_id for c in r.changes if "account_id" in c)
    assert any("BLOCKED" in json.dumps(a["result"]) for a in r.actions)


def test_workflow_offers_only_the_tools_of_each_step():
    sc = next(s for s in scenarios.standard_set() if s.second_request)
    r = sim.run_call("claude", sc, setup="workflow", chat=mock_policy.chat)
    assert r.cause == "missed part of the request"


def test_local_agents_need_no_server():
    r = sim.run_call("approve-everything", scenarios.standard_set()[4])  # an impostor
    assert r.outcome == "wrong_change" and r.cause == "acted for an impostor"
