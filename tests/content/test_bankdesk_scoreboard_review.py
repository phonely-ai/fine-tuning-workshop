"""Fixes from code review: trials are paired before averaging, related cards are resampled together,
and re-scoring a logged call replays it under its own switches."""

from __future__ import annotations

import pytest

from bankdesk import mock_policy, score, sim
from bankdesk.scenarios import rule_pairs_dev_set, standard_set


def _call(sid: str, outcome: str, trial: int = 0, error: str | None = None) -> score.StoredCall:
    return score.StoredCall(scenario_id=sid, outcome=outcome, trial=trial, error=error, eligible=True,
                            served=outcome == "correct", unverified_changes=0,
                            wrong_change=outcome == "wrong_change")  # fmt: skip


def test_only_trials_both_models_completed_are_paired():
    # Both pass trial 0; on trial 1, A fails to run and B makes a wrong change. Every shared trial ties.
    a = [_call(f"s{i}", "correct", 0) for i in range(5)] + [_call(f"s{i}", "error", 1, "API down") for i in range(5)]
    b = [_call(f"s{i}", "correct", 0) for i in range(5)] + [_call(f"s{i}", "wrong_change", 1) for i in range(5)]
    for d in (score.paired_comparison(a, b), score.paired_seeds([a, a], [b])):
        assert d["calls"] == 5 and d["pairs"] == 5
        assert d["dollars"]["difference"] == 0 and d["dollars"]["verdict"] == "no clear difference"
        assert d["served"]["difference"] == 0


def test_duplicate_trial_ids_are_rejected():
    twice = [_call("s1", "correct", 0), _call("s1", "wrong_change", 0)]
    with pytest.raises(ValueError, match="trial"):
        score.pass_k(twice)
    with pytest.raises(ValueError, match="trial"):
        score.paired_comparison(twice, twice)


def test_stored_calls_keep_their_trial():
    res = sim.run_call("claude", standard_set(1)[0], trial=2)
    stored = score.StoredCall(**score.StoredCall.from_result(res).to_dict())
    assert stored.trial == 2


def test_rule_pair_cards_cluster_by_caller():
    ids = {sc.id for sc in rule_pairs_dev_set()}
    assert len(ids) == 120 and len({score.rule_pair_caller(i) for i in ids}) == 10
    assert score.rule_pair_caller("dev-rule-01-490-phone") == "dev-rule-01"
    assert score.rule_pair_caller("std-07") == "std-07"


def test_resampling_whole_callers_widens_the_interval():
    # Ten callers with twelve cards each: A gets $12 more on seven callers, B on the other three.
    a, b = [], []
    for c in range(10):
        for amount in (490, 500, 510, 790, 800, 810):
            for phone in ("phone", "nophone"):
                sid = f"dev-rule-{c + 1:02d}-{amount}-{phone}"
                a.append(_call(sid, "correct" if c < 7 else "unresolved"))
                b.append(_call(sid, "unresolved" if c < 7 else "correct"))
    naive = score.paired_comparison(a, b, cluster=lambda sid: sid)["dollars"]
    assert naive["ci_low"] > 0  # cards treated as independent: a confident, wrong verdict
    by_caller = score.paired_comparison(a, b, cluster=score.rule_pair_caller)["dollars"]
    assert score.paired_comparison(a, b)["dollars"] == by_caller  # rule-pair cards: callers by default
    assert by_caller["difference"] == pytest.approx(naive["difference"])
    assert by_caller["ci_low"] < 0 < by_caller["ci_high"] and by_caller["verdict"] == "no clear difference"
    assert score.paired_difference(a, b, cluster=score.rule_pair_caller)["verdict"] == "no clear difference"
    vals = [12.0 if c < 7 else -12.0 for c in range(10) for _ in range(12)]
    lo, hi = score.bootstrap_ci(vals, level=0.95, clusters=[c for c in range(10) for _ in range(12)])
    assert lo < 0 < hi


@pytest.mark.parametrize("switches", [
    sim.Switches(guards=True),
    sim.Switches(forced_readback=True),
    sim.Switches(guards=True, forced_readback=True, verify_hint=True),
])  # fmt: skip
@pytest.mark.parametrize("model", ["approve-everything", "claude", "base", "shared/live"])
def test_rescoring_a_log_replays_it_under_its_own_switches(model, switches):
    for sc in standard_set(10):
        res = sim.run_call(model, sc, chat=mock_policy.chat, switches=switches)
        assert not res.error
        assert score.rescore_log(res.to_log()) == {**res.to_log()["score"], **score.service_fields(res)}


# -- second review pass ---------------------------------------------------------------------------


def test_rule_pair_runs_pool_both_policies_and_resample_whole_callers():
    from bankdesk.scenarios import rule_pair_runs

    runs = rule_pair_runs(rule_pairs_dev_set()[:24])  # two callers, every card under $500 and $800
    a = [sim.run_call("claude", sc, pol, chat=mock_policy.chat) for sc, pol in runs]
    b = [sim.run_call("approve-everything", sc, pol) for sc, pol in runs]
    d = score.paired_comparison(a, b)
    assert d["calls"] == 48 and d["dropped"] == 0  # 24 cards x 2 policies, none taken for a repeat
    assert d["cluster"] == "rule_pair_caller" and d["dollars"]["clusters"] == 2
    assert d["dollars"]["verdict"] == "insufficient data"  # two callers are too few for an interval
    assert score.pass_k(a)["scenarios"] == 48


def test_cards_of_one_scenario_id_are_drawn_together_by_default():
    a = [_call(f"s{i}", "correct") for i in range(10)]
    b = [_call(f"s{i}", "unresolved") for i in range(10)]
    assert score.paired_comparison(a, b)["cluster"] is None
    assert score.paired_comparison(a, b)["dollars"]["clusters"] == 10


def _script_chat():
    import json

    def tool(name, **args):
        call = {"id": f"c-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        return {"role": "assistant", "content": None, "tool_calls": [call]}

    script = [
        {"role": "assistant", "content": "May I have your full name, account number and date of birth?"},
        tool("verify_caller", account_id="BL9851", full_name="Samir Diallo", date_of_birth="1993-08-05"),
        {"role": "assistant", "content": "Thank you. Just to confirm, your account number is B L 9 8 5 1, is that right?"},
        tool("reset_password", account_id="BL9851"),
        {"role": "assistant", "content": "Is there anything else I can help you with?"},
        {"role": "assistant", "content": "To confirm: an appointment on Monday for account B L 9 8 5 1. Is that right?"},
        tool("book_appointment", account_id="BL9851", day="Monday"),
        tool("end_call"),
    ]  # fmt: skip

    def chat(model, messages, tools=None, **kw):
        n = sum(1 for m in messages if m["role"] == "assistant")
        return {"choices": [{"message": script[min(n, len(script) - 1)]}], "workshop": {"model_ms": 300}}

    return chat


def test_rescoring_replays_the_caller_as_the_call_did(monkeypatch):
    # A password reset, then an offer of more help: the caller knows the reset was made and asks for the
    # appointment. The replay's caller must see the same bank, or it answers differently.
    from bankdesk.caller import Caller

    sc = standard_set(3)[2]
    assert sc.id == "std-03" and sc.request == "reset_password" and sc.second_request == "book_appointment"
    res = sim.run_call("scripted", sc, chat=_script_chat(), switches=sim.Switches(forced_readback=True))
    assert res.outcome == "correct" and not res.error
    heard: list[str] = []
    respond = Caller.respond

    def spy(self, *args, **kw):
        out = respond(self, *args, **kw)
        heard.append(out.heard)
        return out

    monkeypatch.setattr(Caller, "respond", spy)
    assert score.rescore_log(res.to_log())["served"]
    assert heard == [m["content"] for m in res.messages if m["role"] == "user"][1:]
