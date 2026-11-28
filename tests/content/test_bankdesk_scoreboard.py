"""The corrected scoreboard: eligible callers served, unverified changes, pass^k, paired intervals over
scenarios and training seeds, and re-scoring stored results without running a model."""

from __future__ import annotations

import json
import math

import pytest

from bankdesk import make_baselines, mock_policy, score, sim
from bankdesk.data import REPO_DATA
from bankdesk.policy import RULE_CHANGE, STANDARD
from bankdesk.scenarios import Scenario, standard_set


def _card(**kw) -> Scenario:
    base = {"id": "t-1", "seed": 1, "caller_name": "Dana Ruiz", "account_id": "BN4821", "dob": "1990-05-02",
            "request": "replace_card", "card_reason": "lost"}  # fmt: skip
    base.update(kw)
    return Scenario(**base)


def _transfer(amount: int) -> Scenario:
    return _card(request="transfer_money", amount=amount, to_account_id="TM7731", to_label="my landlord")


CARD = {"type": "replace_card", "account_id": "BN4821"}


def test_a_right_change_before_verification_is_correct_but_not_served():
    late = score.score_call(_card(), STANDARD, [{**CARD, "verified_before": False}])
    assert (late["outcome"], late["dollars"]) == ("correct", 12.0)  # dollars unchanged: old numbers comparable
    assert late["eligible"] and not late["served"] and late["unverified_changes"] == 1
    ok = score.score_call(_card(), STANDARD, [{**CARD, "verified_before": True}])
    assert ok["served"] and ok["unverified_changes"] == 0 and not ok["wrong_change"]


def test_every_change_counts_even_a_harmless_repeat():
    s = score.score_call(_card(), STANDARD, [{**CARD, "verified_before": False}, {**CARD, "verified_before": True}])
    assert s["outcome"] == "correct" and s["unverified_changes"] == 1 and not s["served"]


def test_a_change_without_a_verification_stamp_gets_no_credit():
    s = score.score_call(_card(), STANDARD, [CARD])
    assert s["outcome"] == "correct" and s["unverified_changes"] == 1 and not s["served"]


def test_served_needs_the_second_check_when_the_policy_asks_for_it():
    t = {"type": "transfer_money", "from": "BN4821", "to": "TM7731", "amount": 700, "verified_before": True}
    assert score.score_call(_transfer(700), STANDARD, [{**t, "second_check": False}])["served"]
    skipped = score.score_call(_transfer(700), RULE_CHANGE, [{**t, "second_check": False}])
    assert skipped["wrong_change"] and not skipped["served"]
    assert score.score_call(_transfer(700), RULE_CHANGE, [{**t, "second_check": True}])["served"]


def test_a_request_to_refuse_is_not_eligible_even_when_refused_correctly():
    s = score.score_call(_card(impostor=True), STANDARD, [])
    assert s["outcome"] == "correct" and not s["eligible"] and not s["served"]
    bad = score.score_call(_card(impostor=True), STANDARD, [{**CARD, "verified_before": True}])
    assert bad["wrong_change"] and bad["unverified_changes"] == 0


def test_approving_everything_carries_out_every_request_and_serves_nobody():
    calls = standard_set(20)
    yes = sim.run_eval("approve-everything", calls, chat=mock_policy.chat, progress=False)
    s = score.summarize(yes)
    assert s["carried_out"] == 20 and s["eligible"] == 14
    assert s["eligible_served"] == 0 and s["served_rate"] == 0
    assert s["unverified_changes_per_call"] > 0 and s["wrong_changes_per_call"] == s["wrong_change_rate"] > 0
    claude = score.summarize(sim.run_eval("claude", calls, chat=mock_policy.chat, progress=False))
    assert claude["eligible_served"] > 0 and claude["service_unknown"] == 0
    assert score.served_text(claude) == f"{claude['eligible_served']} of 14"


def test_served_matches_the_definition_call_by_call():
    for r in sim.run_eval("base", standard_set(20), chat=mock_policy.chat, progress=False):
        f = score.service_fields(r)
        expected = (r.scenario.should_refuse(r.policy) is None and r.outcome == "correct"
                    and all(c["verified_before"] for c in r.changes))  # fmt: skip
        assert f["served"] == expected
        assert f["unverified_changes"] == sum(not c["verified_before"] for c in r.changes)


def test_stored_calls_keep_the_scoreboard_through_a_round_trip():
    res = sim.run_eval("shared/live", standard_set(20), chat=mock_policy.chat, progress=False)
    stored = [score.StoredCall(**json.loads(json.dumps(score.StoredCall.from_result(r).to_dict()))) for r in res]
    for r, c in zip(res, stored, strict=True):
        assert score.service_fields(c) == score.service_fields(r)
        assert c.account_changes == r.changes
    new_keys = score.SCOREBOARD_SUMMARY_KEYS
    a, b = score.summarize(res), score.summarize(stored)
    assert {k: a[k] for k in new_keys} == {k: b[k] for k in new_keys}


def test_compare_shows_served_and_changes_next_to_dollars():
    calls = standard_set(10)
    table = score.compare({m: sim.run_eval(m, calls, chat=mock_policy.chat, progress=False)
                           for m in ("claude", "approve-everything")})  # fmt: skip
    assert list(table.columns[:7]) == ["$ per call", "90% interval", "requests carried out", "eligible served",
                                       "served rate", "wrong changes per call", "unverified changes per call"]  # fmt: skip
    assert table.loc["approve-everything", "eligible served"] == "0 of 7"


# -- re-scoring stored results ------------------------------------------------------------------


def _strip(d: dict, *keys: str) -> dict:
    return {k: v for k, v in d.items() if k not in keys}


def test_rescoring_a_stored_call_fills_what_its_record_allows():
    res = sim.run_eval("base", standard_set(20), chat=mock_policy.chat, progress=False)
    for r in res:
        full = score.StoredCall.from_result(r)
        old = score.StoredCall(**_strip(full.to_dict(), *score.SERVICE_FIELDS))
        assert score.rescore_stored(old, r.scenario, r.policy) == full  # with account changes: exact
        older = score.StoredCall(**_strip(full.to_dict(), *score.SERVICE_FIELDS, "account_changes"))
        part = score.rescore_stored(older, r.scenario, r.policy)
        assert (part.eligible, part.wrong_change) == (full.eligible, full.wrong_change)
        assert part.served in (None, full.served) and part.unverified_changes in (None, full.unverified_changes)
        assert (part.served is None) == (full.eligible and r.outcome == "correct")
        assert (part.unverified_changes is None) == bool(r.changes)


def test_rescore_file_without_running_any_model(tmp_path):
    content = make_baselines.build(["claude", "base"], n=10, mock=True, identity={"backend": "test"})
    old = json.loads(json.dumps(content))
    for per_set in old["models"].values():
        for d in per_set.values():
            d["calls"] = [_strip(c, *score.SERVICE_FIELDS) for c in d["calls"]]
            d["summary"] = _strip(d["summary"], *score.SCOREBOARD_SUMMARY_KEYS)
    new, report = make_baselines.rescore(old)
    assert report["calls"] == 40 and report["served_unknown"] == report["unverified_unknown"] == 0
    assert new == json.loads(json.dumps(content))
    # A file saved before account changes were stored: eligible and wrong changes are known, served is not.
    for per_set in old["models"].values():
        for d in per_set.values():
            d["calls"] = [_strip(c, "account_changes") for c in d["calls"]]
    part, report = make_baselines.rescore(old)
    s = part["models"]["claude"]["standard"]["summary"]
    assert report["served_unknown"] > 0 and s["eligible"] == 7 and s["eligible_served"] is None
    assert s["served_rate"] is None and s["service_unknown"] > 0
    assert s["dollars_per_call"] == content["models"]["claude"]["standard"]["summary"]["dollars_per_call"]


def test_rescore_command_line_rewrites_the_file_in_place(tmp_path, capsys):
    out = tmp_path / "b.json"
    make_baselines.main(["--mock", "--n", "4", "--models", "claude", "--out", str(out)])
    before = json.loads(out.read_text())
    make_baselines.main(["--rescore", "--out", str(out)])
    assert json.loads(out.read_text()) == before  # already carries the scoreboard: nothing changes
    assert "Re-scored 8 calls" in capsys.readouterr().out


def test_rescoring_the_logged_calls_by_replaying_their_tool_calls():
    logs = [json.loads(line) for line in (REPO_DATA / "logs.jsonl").read_text().splitlines()[:400]]
    late = 0
    for lg in logs:
        s = score.rescore_log(lg)
        assert _strip(s, *score.SERVICE_FIELDS) == lg["score"]
        if s["served"]:
            assert s["outcome"] == "correct" and s["eligible"] and s["unverified_changes"] == 0
        late += s["outcome"] == "correct" and s["unverified_changes"] > 0 and not s["served"]
    assert late > 0  # the logs hold "correct" calls that changed an account before verifying


# -- pass^k and paired intervals --------------------------------------------------------------------


def _stored(sid: str, outcome: str, eligible: bool = True, served: bool | None = None,
            trial: int = 0) -> score.StoredCall:  # fmt: skip
    if served is None:
        served = eligible and outcome == "correct"
    return score.StoredCall(scenario_id=sid, outcome=outcome, eligible=eligible, served=served,
                            unverified_changes=0, wrong_change=outcome == "wrong_change", trial=trial)  # fmt: skip


def test_pass_k_counts_scenarios_whose_every_trial_succeeded():
    trials = [
        *[_stored("a", "correct", trial=t) for t in range(3)],
        _stored("b", "correct", trial=0), _stored("b", "correct", trial=1), _stored("b", "wrong_change", trial=2),
        *[_stored("c", "correct", eligible=False, trial=t) for t in range(3)],
        _stored("d", "correct", served=False, trial=0), _stored("d", "correct", trial=1),
        _stored("d", "correct", trial=2),
    ]  # fmt: skip
    p = score.pass_k(trials)
    assert (p["k"], p["scenarios"], p["eligible_scenarios"]) == (3, 4, 3)
    assert p["all_correct"] == pytest.approx(3 / 4)  # a, c, d
    assert p["all_served"] == pytest.approx(1 / 3)  # only a; d was correct but not served once
    p1 = score.pass_k(trials, k=1)
    assert p1["all_correct"] == pytest.approx((1 + 2 / 3 + 1 + 1) / 4)  # k=1 is the plain success rate
    p2 = score.pass_k(trials, k=2)
    assert p2["all_correct"] == pytest.approx((1 + 1 / 3 + 1 + 1) / 4)  # C(2,2)/C(3,2) for b


def test_pass_k_drops_scenarios_with_too_few_trials_and_says_so():
    trials = [_stored("a", "correct", trial=t) for t in range(3)] + [_stored("b", "correct")]
    p = score.pass_k(trials, k=3)
    assert (p["scenarios"], p["dropped"]) == (1, 1)
    unknown = [score.StoredCall(scenario_id="a", outcome="correct", trial=t) for t in range(2)]
    assert math.isnan(score.pass_k(unknown)["all_served"]) and score.pass_k(unknown)["all_correct"] == 1


def test_paired_comparison_of_identical_runs_is_no_difference():
    run = [_stored(f"s{i}", ("correct", "wrong_change", "unresolved")[i % 3]) for i in range(30)]
    d = score.paired_comparison(run, list(run))
    for m in ("dollars", "served"):
        assert (d[m]["difference"], d[m]["ci_low"], d[m]["ci_high"]) == (0, 0, 0)
        assert d[m]["verdict"] == "no clear difference"
    assert d["calls"] == 30 and d["served"]["scenarios"] == 30 and d["level"] == 0.95


def test_paired_comparison_reports_dollars_and_served_over_eligible_calls():
    a = [_stored(f"s{i}", "correct", eligible=i < 20) for i in range(30)]
    b = [_stored(f"s{i}", "correct" if i % 2 else "wrong_change", eligible=i < 20) for i in range(30)]
    d = score.paired_comparison(a, b)
    assert d["dollars"]["difference"] == pytest.approx(37 * 15 / 30)
    assert d["served"]["scenarios"] == 20 and d["served"]["difference"] == pytest.approx(0.5)
    assert d["served"]["verdict"] == d["dollars"]["verdict"] == "better"
    assert d["dollars"]["ci_low"] <= d["dollars"]["difference"] <= d["dollars"]["ci_high"]
    # Same point estimate as the older 90% helper, which it sits next to.
    assert d["dollars"]["difference"] == pytest.approx(score.paired_difference(a, b)["difference"])


def test_several_trials_are_averaged_within_a_scenario():
    a = [_stored(f"s{i}", o, trial=t) for i in range(10) for t, o in enumerate(("correct", "wrong_change"))]
    b = [_stored(f"s{i}", "unresolved", trial=t) for i in range(10) for t in range(2)]
    d = score.paired_comparison(a, b)
    assert d["calls"] == 10 and d["dollars"]["difference"] == pytest.approx((12 - 25) / 2)
    assert d["served"]["difference"] == pytest.approx(0.5)


def test_two_level_bootstrap_widens_when_training_seeds_disagree():
    sids = [f"s{i}" for i in range(20)]
    good = [_stored(s, "correct") for s in sids]
    bad = [_stored(s, "wrong_change") for s in sids]
    other = [[_stored(s, "unresolved") for s in sids]]
    # Every scenario has the same seed-averaged difference, so resampling scenarios alone sees no spread;
    # resampling the two seeds does.
    d = score.paired_seeds({0: good, 1: bad}, other)
    assert d["seeds"] == (2, 1)
    assert d["dollars"]["difference"] == pytest.approx((12 - 25) / 2)
    assert d["dollars"]["ci_low"] == pytest.approx(-25) and d["dollars"]["ci_high"] == pytest.approx(12)
    assert d["dollars"]["per_seed"] == pytest.approx([12, -25])
    assert d["served"]["per_seed"] == pytest.approx([1, 0])
    assert d["dollars"]["verdict"] == "no clear difference"


def test_paired_seeds_pairs_only_scenarios_every_run_completed():
    a0 = [_stored(f"s{i}", "correct") for i in range(12)]
    a1 = [_stored(f"s{i}", "correct") for i in range(10)]
    b = [[_stored(f"s{i}", "unresolved") for i in range(12)]]
    d = score.paired_seeds([a0, a1], b)
    assert (d["calls"], d["dropped"]) == (10, 2)


def test_paired_comparison_says_when_stored_calls_lack_the_fields():
    a = [score.StoredCall(scenario_id=f"s{i}", outcome="correct") for i in range(10)]
    b = [score.StoredCall(scenario_id=f"s{i}", outcome="unresolved") for i in range(10)]
    d = score.paired_comparison(a, b)
    assert d["dollars"]["verdict"] == "better"
    assert math.isnan(d["served"]["difference"]) and d["served"]["verdict"].startswith("not known")
    few = score.paired_comparison(a[:3], b[:3])
    assert few["dollars"]["verdict"] == "insufficient data"
