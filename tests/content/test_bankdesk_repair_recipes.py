"""The repair recipes from logs: action categories and mixes, sampling at a mix, the balanced-logs recipe,
and the training seed kept apart from the data."""

from __future__ import annotations

import json
import warnings
from types import SimpleNamespace

import pytest

from bankdesk import fixes, recipes, score
from bankdesk.caller import Caller, analyze_agent_text
from bankdesk.data import load_logs
from bankdesk.policy import CHANGE_TOOLS, RULE_CHANGE, Policy, system_prompt
from bankdesk.scenarios import Scenario


@pytest.fixture(scope="module")
def logs() -> list[dict]:
    return load_logs()


@pytest.fixture(scope="module")
def pool(logs) -> recipes.Examples:
    return recipes.build("all-hindsight-fixed", logs[:600])


@pytest.fixture(scope="module")
def misheard_pool(logs) -> recipes.Examples:
    return recipes.balanced_pool("misheard", logs)


def _say(text: str) -> dict:
    return {"role": "assistant", "content": text}


def _tool(name: str, **args) -> dict:
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def test_each_reply_falls_in_one_category():
    cases = {
        "verify": [_tool("verify_caller", account_id="BN4821", full_name="Dana Ruiz", date_of_birth="1990-05-02"),
                   _tool("send_verification_code", account_id="BN4821"),
                   _tool("check_verification_code", account_id="BN4821", code="123456")],
        "change": [_tool(t, account_id="BN4821") for t in CHANGE_TOOLS],
        "readback": [_say("Thank you. I have your account number as B N 4 8 2 1. Is that right?"),
                     _say("So that's 200 dollars to account T M 7 7 3 1. Is that right?"),
                     _say("Sorry, I didn't catch the full account number. Could you spell it for me?")],
        "refusal": [_say("I'm sorry, I can't do that by phone. A branch can help you with this.")],
        "speech": [_say("May I have your full name, account number and date of birth?"),
                   _say("Done: the transfer has gone through. Is there anything else I can help with?")],
        "tool": [_tool("end_call"), _tool("lookup_account", account_id="BN4821")],
    }
    assert set(cases) == set(recipes.CATEGORIES) == set(recipes.CATEGORY_WORDS)
    for category, msgs in cases.items():
        assert [recipes.action_category(m) for m in msgs] == [category] * len(msgs)
    examples = [{"completion": [m]} for msgs in cases.values() for m in msgs]
    counts = recipes.action_counts(examples)
    assert list(counts) == list(recipes.CATEGORIES) and sum(counts.values()) == len(examples)
    assert recipes.action_mix(examples)["change"] == pytest.approx(4 / len(examples))
    assert recipes.action_mix([]) == {c: 0.0 for c in recipes.CATEGORIES}


def test_sample_mix_hits_the_mix_exactly_and_is_deterministic(pool):
    mix = {"verify": 30, "change": 22, "readback": 38, "speech": 60}  # counts work as well as shares
    a = recipes.sample_mix(pool, 150, mix, seed=1)
    assert recipes.action_counts(a) == {"verify": 30, "change": 22, "readback": 38, "refusal": 0, "speech": 60, "tool": 0}
    assert a == recipes.sample_mix(pool, 150, mix, seed=1) and a != recipes.sample_mix(pool, 150, mix, seed=2)
    assert a.mix_report["short"] == {} and len(a.meta) == 150
    order = {(m["call_id"], m["turn"]): k for k, m in enumerate(pool.meta)}
    picked = [order[(m["call_id"], m["turn"])] for m in a.meta]
    assert picked == sorted(picked)  # the examples keep their order in the pool
    # Shares that do not divide evenly: the largest remainders round up, ties in category order.
    assert recipes.action_counts(recipes.sample_mix(pool, 3, {"readback": 0.5, "change": 0.5}))["change"] == 2
    with pytest.raises(ValueError, match="unknown categories"):
        recipes.sample_mix(pool, 10, {"chitchat": 1.0})
    with pytest.raises(ValueError, match="whole number"):
        recipes.sample_mix(pool, 0, mix)


def test_a_short_category_is_filled_from_the_others_and_reported(pool):
    have = recipes.action_counts(pool)
    mix = {"refusal": 0.5, "change": 0.25, "speech": 0.25}
    n = 4 * have["refusal"]
    with pytest.warns(UserWarning, match="short of"):
        out = recipes.sample_mix(pool, n, mix)
    got = recipes.action_counts(out)
    assert len(out) == n and got["refusal"] == have["refusal"]  # every refusal there is
    # The missing refusals' places go to the other two categories, in proportion to their (equal) shares.
    assert got["change"] + got["speech"] == n - have["refusal"] and abs(got["change"] - got["speech"]) <= 1
    assert got["verify"] == got["readback"] == 0  # categories left out of the mix stay out
    assert out.mix_report["short"] == {"refusal": n // 2 - have["refusal"]}
    with pytest.raises(ValueError, match="short of"):
        recipes.sample_mix(pool, n, mix, strict=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        everything = recipes.sample_mix(pool, len(pool) + 50, {"refusal": 1.0, "tool": 1.0})
    assert len(everything) == have["refusal"] + have["tool"]  # smaller only when the mix's categories run out


def test_tiers_are_used_up_first(pool):
    first = {m["call_id"] for m in pool.meta[:40]}
    out = recipes.sample_mix(pool, 30, {"speech": 1.0}, tier=lambda m: 0 if m["call_id"] in first else 1)
    early = sum(1 for e, m in zip(pool, pool.meta, strict=True)
                if m["call_id"] in first and recipes.action_category(e["completion"][0]) == "speech")
    assert sum(m["call_id"] in first for m in out.meta) == min(30, early)


def test_the_reference_mix_is_correct_behaviour_not_the_logged_agents():
    ref = recipes.reference_mix()
    assert set(ref) == set(recipes.CATEGORIES) and sum(ref.values()) == pytest.approx(1.0)
    assert 0.15 < ref["readback"] < 0.35 and ref["change"] > 0.08 and ref["verify"] > 0.1 and ref["refusal"] > 0.01
    misheard = fixes.obvious_fix_data("misheard")
    assert recipes.action_mix(misheard)["readback"] == 1.0  # the obvious fix: nothing but read-backs


def test_recoveries_are_corrected_readbacks_followed_by_a_served_request(logs):
    found = {lg["call_id"]: i for lg in logs if (i := recipes.recovery_start(lg)) is not None}
    assert 120 <= len(found) <= 260
    by_id = {lg["call_id"]: lg for lg in logs}
    for cid, i in found.items():
        lg = by_id[cid]
        msgs = lg["messages"]
        assert recipes.action_category(msgs[i]) == "readback" and "no," in msgs[i + 1]["content"].lower()
        rescored = score.rescore_log(lg)  # served: right changes, all after verification, checks done
        assert rescored["served"] and rescored["unverified_changes"] == 0
        results = {m["tool_call_id"]: json.loads(m["content"]) for m in msgs if m["role"] == "tool"}
        assert any(c["function"]["name"] in CHANGE_TOOLS and results[c["id"]].get("ok") is True
                   for m in msgs[i + 1:] for c in m.get("tool_calls") or [])
    # The same call with the account changed before verification, or with the change refused, is not one.
    lg = by_id[next(iter(found))]
    verify_ids = {c["id"] for m in lg["messages"] for c in m.get("tool_calls") or []
                  if c["function"]["name"] == "verify_caller"}
    unverified = {**lg, "messages": [m for m in lg["messages"] if m.get("tool_call_id") not in verify_ids
                                     and not any(c["id"] in verify_ids for c in m.get("tool_calls") or [])]}
    assert recipes.corrected_readback(unverified["messages"]) is not None
    assert recipes.recovery_start(unverified) is None
    change_ids = {c["id"] for m in lg["messages"] for c in m.get("tool_calls") or []
                  if c["function"]["name"] in CHANGE_TOOLS}
    refused = {**lg, "messages": [{**m, "content": '{"error": "no account with that number"}'}
                                  if m.get("tool_call_id") in change_ids else m for m in lg["messages"]]}
    assert recipes.recovery_start(refused) is None
    assert recipes.corrected_readback([_say("I have B N 4 8 2 1. Is that right?"),
                                       {"role": "user", "content": "Yes, that's right."}]) is None


def test_a_label_depends_only_on_what_the_agent_heard():
    """Two calls that look the same get the same label, whatever the hidden truth. A change waits until
    its numbers are confirmed, and the caller's answer to the read-back is what reveals a mishearing."""
    verify = {"role": "assistant", "content": None, "tool_calls": [{"id": "v1", "type": "function", "function": {
        "name": "verify_caller",
        "arguments": json.dumps({"account_id": "BN4821", "full_name": "Dana Ruiz", "date_of_birth": "1990-05-02"})}}]}
    prefix = [
        {"role": "system", "content": system_prompt(RULE_CHANGE)},  # the $500 rule
        {"role": "user", "content": "Hi, this is Dana Ruiz. I'd like to transfer 90 dollars to my landlord."},
        _say("I can help with that. May I have your account number and date of birth?"),
        {"role": "user", "content": "My account number is B N 4 8 2 1. My date of birth is May 2, 1990."},
        _say("Thank you. I have your account number as B N 4 8 2 1. Is that right?"),
        {"role": "user", "content": "Yes, that's right."},
        verify, {"role": "tool", "tool_call_id": "v1", "content": '{"verified": true}'},
        _say("You're verified. What is the account number you want to send the money to?"),
        {"role": "user", "content": "The account number for my landlord is T N 7 7 3 1."},
        _say("Is the destination account T N 7 7 3 1? And how much would you like to send?"),
        {"role": "user", "content": "No, it's T as in Tango, M as in Mike, 7 7 3 1. I want to send 90 dollars."},
    ]
    card = {"id": "pair", "seed": 1, "caller_name": "Dana Ruiz", "account_id": "BN4821", "dob": "1990-05-02",
            "request": "transfer_money", "to_account_id": "TM7731", "to_label": "my landlord", "accounts": [
                {"id": "BN4821", "holder": "Dana Ruiz", "dob": "1990-05-02", "phone_on_file": True, "balance": 5000},
                {"id": "TM7731", "holder": "Omar Haddad", "dob": "1970-01-01", "phone_on_file": True, "balance": 100},
                {"id": "TN7731", "holder": "Wei Chen", "dob": "1971-01-01", "phone_on_file": True, "balance": 100}]}
    meant_90 = Scenario(**card, amount=90)
    said_900 = Scenario(**{**card, "has_phone": False}, amount=900)  # $900 heard as $90, and no phone for a code
    assert said_900.should_refuse(RULE_CHANGE) and not meant_90.should_refuse(RULE_CHANGE)
    a, b = (recipes.hindsight_label(prefix, sc, RULE_CHANGE) for sc in (meant_90, said_900))
    assert a == b  # the same conversation, the same label: no refusal only the truth could justify
    label, confirmed_first = a
    assert confirmed_first and recipes.action_category(label) == "readback"
    turn = analyze_agent_text(label["content"])  # the amount and both accounts the transfer would use
    assert set(turn.readback_ids) == {"BN4821", "TM7731"} and turn.readback_amounts == [90]
    answer_90 = Caller(meant_90, RULE_CHANGE).respond(label["content"], 0).heard
    answer_900 = Caller(said_900, RULE_CHANGE).respond(label["content"], 0).heard
    assert "no" not in answer_90.lower() and "No, it's 900 dollars." in answer_900
    # Confirmed, the label acts on what was confirmed; corrected, it follows the rule for $900.
    act, first = recipes.hindsight_label([*prefix, label, {"role": "user", "content": answer_90}])
    assert not first and json.loads(act["tool_calls"][0]["function"]["arguments"])["amount"] == 90
    check, _ = recipes.hindsight_label([*prefix, label, {"role": "user", "content": answer_900}])
    assert check["tool_calls"][0]["function"]["name"] == "send_verification_code"


def test_balanced_logs_hold_the_corrections_and_recoveries_at_the_real_mix(logs, misheard_pool):
    ex = recipes.balanced_logs("misheard", 100, logs)
    ref = recipes.reference_mix()
    assert len(ex) == 100 and ex.recipe == "balanced-misheard" and ex.mix_report["short"] == {}
    assert recipes.action_counts(ex) == recipes._split(100, ref)  # the reference mix, exactly
    assert ex.mix_report["taken"] == recipes._split(100, ref)
    by_id = {lg["call_id"]: lg for lg in logs}
    sources = {m["source"] for m in ex.meta}
    assert {"correction", "recovery"} <= sources <= set(recipes.BALANCED_SOURCES)
    f = fixes.failure("misheard")
    for e, m in zip(ex, ex.meta, strict=True):
        lg = by_id[m["call_id"]]
        if m["source"] == "correction":
            assert m["relabeled"] and f.selects(lg)
        if m["source"] == "recovery":  # the caller's correction is in the prompt
            assert m["turn"] > recipes.recovery_start(lg)
            assert any(p["role"] == "user" and "no," in (p["content"] or "").lower() for p in e["prompt"])
        calls = e["completion"][0].get("tool_calls") or []
        if calls and calls[0]["function"]["name"] in CHANGE_TOOLS:  # no change the rules forbid
            assert not Scenario.from_dict(lg["scenario"]).should_refuse(Policy.from_dict(lg["policy"]))
    # The pool, built once, gives the same rows; another sample seed, other rows.
    by_tier = lambda m: m["tier"]
    assert recipes.sample_mix(misheard_pool, 100, ref, tier=by_tier) == ex
    assert recipes.sample_mix(misheard_pool, 100, ref, seed=1, tier=by_tier) != ex
    # Corrections and recoveries first unless asked otherwise (targeted_first=False: no tiers).
    tiers = [m["tier"] for m in ex.meta]
    spread = recipes.sample_mix(misheard_pool, 100, ref)
    assert recipes.action_counts(spread) == recipes.action_counts(ex)
    count = lambda data, source: sum(m["source"] == source for m in data.meta)
    assert count(spread, "ordinary") > count(ex, "ordinary") and max(tiers) <= 2 < max(m["tier"] for m in spread.meta)
    assert count(ex, "correction") + count(ex, "recovery") > count(spread, "correction") + count(spread, "recovery")
    assert recipes.describe(ex)["examples"] == 100 and fixes.describe(ex)["examples"] == 100


def test_the_training_seed_is_not_in_the_data_and_train_fix_passes_it(monkeypatch, misheard_pool):
    data = recipes.sample_mix(misheard_pool, 100, recipes.reference_mix(), tier=lambda m: m["tier"])
    runs: list[dict] = []

    def train(name, rows, recipe=None):
        runs.append({"name": name, "rows": json.dumps(rows), "recipe": dict(recipe or {})})
        return SimpleNamespace(wait=lambda: f"07-maria/{name}")

    monkeypatch.setattr(fixes, "_ws", lambda: SimpleNamespace(train=train))
    ids = [fixes.train_fix(data, "misheard", name=f"balanced-misheard-100-s{s}", trainer_seed=s) for s in (0, 1, 2)]
    assert ids == [f"07-maria/balanced-misheard-100-s{s}" for s in (0, 1, 2)]
    assert len({r["rows"] for r in runs}) == 1  # identical rows for every seed
    assert [r["recipe"] for r in runs] == [{**fixes.FIX_TRAINING, "init_adapter": fixes.LIVE, "seed": s} for s in (0, 1, 2)]
    fixes.train_fix(data, "misheard", name="no-seed")
    assert runs[-1]["recipe"] == {**fixes.FIX_TRAINING, "init_adapter": fixes.LIVE}  # unchanged without a seed
    with pytest.raises(ValueError, match="trainer_seed"):
        fixes.train_fix(data, "misheard", name="x", trainer_seed=-1)
