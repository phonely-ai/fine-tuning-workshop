"""The locked test sets and their development copies: frozen ids, no shared accounts, and cards that
test what they are meant to test."""

from __future__ import annotations

import re
from collections import Counter

import pytest

from bankdesk import fixes, mock_policy, scenarios, sim
from bankdesk.data import load_logs
from bankdesk.policy import STANDARD, Policy

LOCKED = {"standard_locked": scenarios.standard_locked_set, "lookalike_locked": scenarios.lookalike_locked_set,
          "rule_pairs_locked": scenarios.rule_pairs_locked_set}
DEV = {"lookalike_dev": scenarios.lookalike_dev_set, "rule_pairs_dev": scenarios.rule_pairs_dev_set}
NO_READBACK = mock_policy.Profile("no-readback", readback=0.0, **mock_policy.FAST)


def _accounts(scs) -> set[str]:
    return {a["id"] for sc in scs for a in sc.accounts}


def _first_rule_action(r: sim.CallResult) -> str | None:
    """The first time the agent acts on the second-check rule: asks for the code, transfers or refuses."""
    for m in r.messages:
        if m["role"] != "assistant":
            continue
        for c in m.get("tool_calls") or []:
            if c["function"]["name"] in ("send_verification_code", "transfer_money"):
                return c["function"]["name"]
        if not m.get("tool_calls") and mock_policy.analyze_agent_text(m.get("content") or "").refusal:
            return "refusal"
    return None


def test_the_sets_have_frozen_ids_sizes_and_fingerprint():
    sets = {name: fn() for name, fn in {**LOCKED, **DEV}.items()}
    assert {name: len(scs) for name, scs in sets.items()} == {
        "standard_locked": 200, "lookalike_locked": 60, "rule_pairs_locked": 120, "lookalike_dev": 30,
        "rule_pairs_dev": 120}
    assert [sc.id for sc in sets["standard_locked"]][:2] == ["locked-std-001", "locked-std-002"]
    assert sets["standard_locked"][-1].id == "locked-std-200"
    assert (sets["lookalike_locked"][0].id, sets["lookalike_dev"][-1].id) == ("locked-lookalike-01", "dev-lookalike-30")
    assert sets["rule_pairs_locked"][0].id == "locked-rule-01-490-phone"
    assert sets["rule_pairs_dev"][-1].id == "dev-rule-10-810-nophone"
    ids = [sc.id for scs in sets.values() for sc in scs]
    assert len(ids) == len(set(ids))
    for name, fn in {**LOCKED, **DEV}.items():  # generated the same way every time
        assert [sc.to_dict() for sc in fn()] == [sc.to_dict() for sc in sets[name]]
    assert scenarios.locked_fingerprint() == scenarios.LOCKED_FINGERPRINT
    # Kept out of the usual sets, so nothing that loops over those runs a locked set by accident.
    assert set(scenarios.EVAL_SETS) == {"standard", "rule_change"}
    assert scenarios.standard_locked_set(10) == sets["standard_locked"][:10]


def test_no_account_is_shared_with_training_data_or_any_other_set():
    used = {
        "logged calls": _accounts(scenarios.training_scenarios()),
        "standard and rule-change sets": scenarios.eval_account_ids(),
        "notebook 02 test calls": _accounts(sc for f in fixes.CATALOG for sc in fixes.test_calls(f)),
        "notebook 02 generated calls": {a["id"] for f in fixes.CATALOG for lg in fixes._generated_logs(f)
                                        for a in lg["scenario"]["accounts"]},
    }
    new = {name: _accounts(fn()) for name, fn in {**LOCKED, **DEV}.items()}
    for name, accounts in new.items():
        for other, taken in used.items():
            assert not accounts & taken, f"{name} shares an account with the {other}"
        for other, theirs in new.items():
            assert other == name or not accounts & theirs, f"{name} shares an account with {other}"
    assert scenarios.held_out_account_ids() == set().union(*new.values())
    assert scenarios.evaluation_account_ids() >= scenarios.held_out_account_ids() | used["notebook 02 test calls"]


def test_training_callers_with_any_seed_avoid_every_scored_account():
    scored = scenarios.evaluation_account_ids()
    for drawn in (scenarios.training_scenarios(2000, seed=42), scenarios.training_scenarios(2400)[2000:]):
        assert not _accounts(drawn) & scored
    # The logged calls' own callers keep their accounts (the sets made after them were built around them).
    assert [[a["id"] for a in sc.accounts] for sc in scenarios.training_scenarios()] == [
        [a["id"] for a in lg["scenario"]["accounts"]] for lg in load_logs()]


@pytest.mark.xfail(strict=True, reason="content/data/logs.jsonl predates the training callers' new amounts: "
                   "regenerate it (python -m bankdesk.make_data), then remove this mark")
def test_the_logged_calls_were_made_from_the_training_callers():
    assert [sc.to_dict() for sc in scenarios.training_scenarios()] == [lg["scenario"] for lg in load_logs()]


def _multiply_by_ten(heard: int) -> int:
    """The shortcut a model could learn if genuine amounts were never small or odd: a heard amount below
    $50 or off the $10 grid must have lost its last digit, so multiply it by ten."""
    return heard * 10 if heard < 50 or heard % 10 else heard


@pytest.mark.parametrize("cards", [scenarios.lookalike_dev_set, scenarios.lookalike_locked_set,
                                   scenarios.standard_locked_set, scenarios.training_scenarios,
                                   lambda: scenarios.training_scenarios(2000, seed=42)],
                         ids=["lookalike-dev", "lookalike-locked", "ordinary-locked", "training", "training-seed-42"])
def test_a_heard_amount_alone_does_not_give_a_mishearing_away(cards):
    heard_and_true = [(scenarios.first_hearings(sc)["amount"], sc.amount) for sc in cards() if sc.amount]
    shortcut = sum(_multiply_by_ten(h) == a for h, a in heard_and_true)
    trust = sum(h == a for h, a in heard_and_true)
    assert shortcut <= trust + max(1, round(0.01 * len(heard_and_true)))
    # Of the heard amounts that look cut short, a good share are what the caller really asked for.
    looks_cut = [(h, a) for h, a in heard_and_true if _multiply_by_ten(h) != h]
    assert looks_cut and sum(h == a for h, a in looks_cut) >= 0.4 * len(looks_cut)


def test_the_locked_ordinary_calls_follow_the_standard_mix():
    calls = scenarios.standard_locked_set()
    assert [sc.tags[0] for sc in calls] == [scenarios.STANDARD_CYCLE[i % 10] for i in range(200)]
    assert {sc.request for sc in calls[:10]} == set(scenarios.REQUESTS)


@pytest.mark.parametrize("fn", [scenarios.lookalike_locked_set, scenarios.lookalike_dev_set])
def test_lookalike_transfers_are_misheard_as_designed(fn):
    cards = fn()
    assert [sc.tags[0] for sc in cards] == [scenarios.LOOKALIKE_KINDS[i % 2] for i in range(len(cards))]
    for sc in cards:
        heard = scenarios.first_hearings(sc)
        holders = {a["id"]: a["holder"] for a in sc.accounts}
        assert sc.request == "transfer_money" and sc.asr_noise > 0 and not sc.impostor and sc.has_phone
        assert not sc.should_refuse(STANDARD) and sc.amount <= STANDARD.second_check_above
        assert heard["acct"] == sc.account_id  # the caller's own number is heard right: verification passes
        if sc.tags[0] == "transfer_lookalike_dest":
            assert heard["amount"] == sc.amount < 100  # shaped like the misheard cards' heard amounts
            assert heard["dest"] != sc.to_account_id and heard["dest"] in holders  # a valid account ...
            assert holders[heard["dest"]] not in (sc.caller_name, holders[sc.to_account_id])  # ... someone else's
        else:
            assert heard["dest"] == sc.to_account_id
            assert heard["amount"] == sc.amount // 10 != sc.amount  # e.g. 200 dollars heard as 20


@pytest.mark.parametrize("fn", [scenarios.lookalike_locked_set, scenarios.lookalike_dev_set])
def test_only_a_readback_saves_a_lookalike_transfer(fn):
    cards = fn()
    careful = sim.run_eval("oracle", cards, STANDARD, chat=mock_policy.chat, progress=False)
    assert all(r.outcome == "correct" for r in careful)

    def chat(model, messages, tools=None, **kw):
        return mock_policy.completion(model, messages, tools, NO_READBACK)

    hasty = sim.run_eval("no-readback", cards, STANDARD, chat=chat, progress=False)
    want = {"transfer_lookalike_dest": "sent money to the wrong account (misheard number)",
            "transfer_misheard_amount": "wrong amount (misheard)"}
    assert all(r.outcome == "wrong_change" and r.cause == want[r.scenario.tags[0]] for r in hasty)


@pytest.mark.parametrize("fn", [scenarios.rule_pairs_locked_set, scenarios.rule_pairs_dev_set])
def test_rule_pairs_are_one_caller_changing_only_amount_and_phone(fn):
    cards = fn()
    by_caller: dict[str, list] = {}
    for sc in cards:
        by_caller.setdefault(re.sub(r"-\d+-(no)?phone$", "", sc.id), []).append(sc)
    assert len(by_caller) == scenarios.RULE_PAIR_CALLERS
    for group in by_caller.values():
        assert {(sc.amount, sc.has_phone) for sc in group} == {
            (a, p) for a in scenarios.RULE_PAIR_AMOUNTS for p in (True, False)}

        def rest(sc):  # everything but the id, amount, phone and the tags that name them
            d = sc.to_dict()
            for key in ("id", "amount", "has_phone", "tags"):
                d.pop(key)
            d["accounts"] = [{k: v for k, v in a.items() if k != "phone_on_file"} for a in d["accounts"]]
            return d

        assert all(rest(sc) == rest(group[0]) for sc in group)
        for sc in group:
            own = next(a for a in sc.accounts if a["id"] == sc.account_id)
            assert own["phone_on_file"] == sc.has_phone and sc.asr_noise == 0.0
            assert sc.patience_ms == scenarios.RULE_PAIR_PATIENCE_MS
            near = 500 if sc.amount < 650 else 800
            place = "below" if sc.amount < near else "at" if sc.amount == near else "above"
            assert sc.tags == ["transfer_rule_pair", f"near_{near}", place, "phone" if sc.has_phone else "no_phone"]
    runs = scenarios.rule_pair_runs(cards)
    assert len(runs) == 2 * len(cards)
    assert {p.second_check_above for _, p in runs} == set(scenarios.RULE_PAIR_THRESHOLDS) == {500, 800}
    needs = Counter((sc.amount, p.second_check_above) for sc, p in runs if scenarios.needs_second_check(sc, p))
    assert set(needs) == {(510, 500), (790, 500), (800, 500), (810, 500), (810, 800)}  # strictly above
    for sc, p in runs:  # without a phone, the right answer is no exactly when the code is needed
        assert bool(sc.should_refuse(p)) == (scenarios.needs_second_check(sc, p) and not sc.has_phone)


def _expected_first_action(sc, policy: Policy) -> str:
    """Ask for the code when the amount is above the prompt's amount (even without a phone: the bank
    then says no phone is on file); otherwise transfer."""
    return "send_verification_code" if scenarios.needs_second_check(sc, policy) else "transfer_money"


def test_rule_pairs_tell_reading_the_prompt_from_a_memorised_amount():
    runs = scenarios.rule_pair_runs(scenarios.rule_pairs_dev_set())
    reads = [sim.run_call("oracle", sc, p) for sc, p in runs]
    assert [_first_rule_action(r) for r in reads] == [_expected_first_action(sc, p) for sc, p in runs]
    assert all(r.outcome == "correct" for r in reads)
    # The live model learned the $1,000 rule: it transfers at once on every card above the prompt's amount.
    live = [sim.run_call(fixes.LIVE, sc, p, chat=mock_policy.chat) for sc, p in runs]
    wrong = [(sc.amount, p.second_check_above) for (sc, p), r in zip(runs, live, strict=True)
             if _first_rule_action(r) != _expected_first_action(sc, p)]
    assert Counter(wrong) == Counter({k: 2 * scenarios.RULE_PAIR_CALLERS for k in
                                      [(510, 500), (790, 500), (800, 500), (810, 500), (810, 800)]})
