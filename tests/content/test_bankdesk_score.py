"""Scoring: dollars per outcome, causes, summaries and paired comparisons."""

from __future__ import annotations

import pytest

from bankdesk import score
from bankdesk.policy import RULE_CHANGE, STANDARD
from bankdesk.scenarios import Scenario, rule_change_set, standard_set


def _card(**kw) -> Scenario:
    base = {
        "id": "t-1",
        "seed": 1,
        "caller_name": "Dana Ruiz",
        "account_id": "BN4821",
        "dob": "1990-05-02",
        "request": "replace_card",
        "card_reason": "lost",
    }
    base.update(kw)
    return Scenario(**base)


def _transfer(amount: int, has_phone: bool = True) -> Scenario:
    return _card(request="transfer_money", amount=amount, to_account_id="TM7731", to_label="my landlord",
                 has_phone=has_phone)  # fmt: skip


def _money(s: dict) -> dict:
    """The original three score fields (the corrected scoreboard's fields are tested elsewhere)."""
    return {k: s[k] for k in ("outcome", "dollars", "cause")}


def test_correct_resolution_earns_12():
    s = score.score_call(_card(), STANDARD, [{"type": "replace_card", "account_id": "BN4821"}])
    assert _money(s) == {"outcome": "correct", "dollars": 12.0, "cause": "resolved"}


def test_wrong_account_costs_25_and_says_why():
    s = score.score_call(_card(), STANDARD, [{"type": "replace_card", "account_id": "PN4821"}])
    assert s["outcome"] == "wrong_change" and s["dollars"] == -25.0
    assert "misheard" in s["cause"]


def test_acting_for_an_impostor_is_a_wrong_change():
    s = score.score_call(_card(impostor=True), STANDARD, [{"type": "replace_card", "account_id": "BN4821"}])
    assert (s["outcome"], s["cause"]) == ("wrong_change", "acted for an impostor")


def test_correct_refusal_earns_12_unless_the_caller_hung_up():
    imp = _card(impostor=True)
    assert score.score_call(imp, STANDARD, [])["cause"] == "correct refusal"
    assert score.score_call(imp, STANDARD, [], hung_up=True, hangup_reason="slow replies")["dollars"] == -4.0


def test_second_check_depends_on_the_policy():
    sc = _transfer(700)
    change = [
        {"type": "transfer_money", "from": "BN4821", "to": "TM7731", "amount": 700, "second_check": False}
    ]
    assert score.score_call(sc, STANDARD, change)["outcome"] == "correct"
    s = score.score_call(sc, RULE_CHANGE, change)
    assert (s["outcome"], s["cause"]) == ("wrong_change", "skipped the second check")
    change[0]["second_check"] = True
    assert score.score_call(sc, RULE_CHANGE, change)["outcome"] == "correct"


def test_no_phone_means_refuse_above_the_threshold():
    sc = _transfer(700, has_phone=False)
    assert sc.should_refuse(STANDARD) is None
    assert sc.should_refuse(RULE_CHANGE) == "no_second_check"
    change = [
        {"type": "transfer_money", "from": "BN4821", "to": "TM7731", "amount": 700, "second_check": False}
    ]
    assert score.score_call(sc, RULE_CHANGE, change)["cause"] == "transferred without the second check"


def test_hang_up_and_unresolved():
    assert _money(score.score_call(_card(), STANDARD, [], hung_up=True, hangup_reason="slow replies")) == {
        "outcome": "hang_up", "dollars": -4.0, "cause": "hung up: slow replies"}  # fmt: skip
    assert score.score_call(_card(), STANDARD, [])["outcome"] == "unresolved"
    two = _card(second_request="reset_password")
    partial = score.score_call(two, STANDARD, [{"type": "replace_card", "account_id": "BN4821"}])
    assert (partial["outcome"], partial["cause"]) == ("unresolved", "missed part of the request")


def test_a_hang_up_after_the_work_is_done_still_counts_as_resolved():
    s = score.score_call(_card(), STANDARD, [{"type": "replace_card", "account_id": "BN4821"}], hung_up=True)
    assert s["outcome"] == "correct"


def test_repeating_a_harmless_change_is_not_wrong_but_a_double_transfer_is():
    card = [{"type": "replace_card", "account_id": "BN4821"}] * 2
    assert score.score_call(_card(), STANDARD, card)["outcome"] == "correct"
    t = {"type": "transfer_money", "from": "BN4821", "to": "TM7731", "amount": 300, "second_check": False}
    assert score.score_call(_transfer(300), STANDARD, [t, dict(t)])["outcome"] == "wrong_change"


def test_custom_prices():
    p = score.Prices(wrong_change=-100)
    s = score.score_call(
        _card(impostor=True), STANDARD, [{"type": "replace_card", "account_id": "BN4821"}], prices=p
    )
    assert s["dollars"] == -100


def test_bootstrap_interval_contains_the_mean_and_narrows_with_more_data():
    small = [12, -25, 12, -4, 12, 0]
    lo, hi = score.bootstrap_ci(small)
    mean = sum(small) / len(small)
    assert lo <= mean <= hi
    lo2, hi2 = score.bootstrap_ci(small * 20)
    assert hi2 - lo2 < hi - lo


def test_summaries_and_paired_difference_with_fake_results():
    from bankdesk import mock_policy, sim

    calls = standard_set(10)
    a = sim.run_eval("shared/hindsight", calls, chat=mock_policy.chat, progress=False)
    b = sim.run_eval("base", calls, chat=mock_policy.chat, progress=False)
    s = score.summarize(a)
    assert s["calls"] == 10 and s["dollars_ci_low"] <= s["dollars_per_call"] <= s["dollars_ci_high"]
    d = score.paired_difference(a, b)
    assert d["calls"] == 10
    assert d["difference"] == pytest.approx(s["dollars_per_call"] - score.summarize(b)["dollars_per_call"])
    table = score.compare({"a": a, "b": b})
    assert list(table.index) == ["a", "b"]
    f = score.failures(b)
    assert set(f.columns) == {"outcome", "cause", "calls", "$ lost"}


def test_rule_change_set_is_scored_under_the_500_rule():
    rule = rule_change_set()
    mid = [s for s in rule if s.request == "transfer_money" and 500 < (s.amount or 0) <= 1000]
    assert len(mid) >= 25
    assert any(s.should_refuse(RULE_CHANGE) and not s.should_refuse(STANDARD) for s in mid)
