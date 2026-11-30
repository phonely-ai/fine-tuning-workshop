"""Switches (guards, prompt, tool hint, forced read-back, clean transcript, clock), trials, and plugging
in an outside agent through the chat function."""

from __future__ import annotations

import json

import pytest

from bankdesk import mock_policy, noise, scenarios, score, sim
from bankdesk.bank import VERIFY_HINT, Bank
from bankdesk.caller import Caller
from bankdesk.policy import STANDARD, long_prompt, short_prompt, standard_prompt
from bankdesk.scenarios import Scenario
from bankdesk.sim import Clock, Switches

ACCOUNTS = [
    {"id": "DN7498", "holder": "Ivan Volkov", "dob": "1970-10-07", "phone_on_file": True, "balance": 5000},
    {"id": "DM7498", "holder": "Clara Nasser", "dob": "1995-08-16", "phone_on_file": True, "balance": 8000},
    {"id": "BT4421", "holder": "Lena Hale", "dob": "1975-05-05", "phone_on_file": True, "balance": 300},
]


def card(**kw) -> Scenario:
    d = {"id": "t-card", "seed": 7, "caller_name": "Ivan Volkov", "account_id": "DN7498", "dob": "1970-10-07",
         "request": "replace_card", "card_reason": "lost", "asr_noise": 0.0, "patience_ms": 12_000,
         "accounts": ACCOUNTS}  # fmt: skip
    return Scenario(**{**d, **kw})


def _key(r: sim.CallResult) -> tuple:
    return (json.dumps(r.messages), r.outcome, r.dollars, r.latencies_ms, r.changes)


# -- switches replace setups without changing them ---------------------------------------------------


@pytest.mark.parametrize("setup", ["standard", "long_prompt", "code_checks"])
@pytest.mark.parametrize("model", ["claude", "base", "approve-everything"])
def test_switches_from_a_setup_give_the_same_calls_as_the_setup(setup, model):
    for sc in scenarios.standard_set(10):
        old = sim.run_call(model, sc, setup=setup, chat=mock_policy.chat)
        new = sim.run_call(model, sc, switches=Switches.from_setup(setup), chat=mock_policy.chat)
        assert _key(old) == _key(new), sc.id


def test_switches_and_a_setup_cannot_be_mixed_and_bad_names_fail_early():
    with pytest.raises(ValueError, match="leave setup='standard'"):
        sim.run_call("oracle", card(), setup="long_prompt", switches=Switches())
    with pytest.raises(ValueError, match="unknown prompt"):
        Switches(prompt="standrad")
    with pytest.raises(ValueError, match="unknown clock"):
        Switches(clock="no-such-model")
    with pytest.raises(ValueError, match="no switches equivalent"):
        Switches.from_setup("workflow")


def test_the_workflow_takes_switches_and_keeps_its_own_step_prompts():
    sc = next(s for s in scenarios.standard_set() if (s.amount or 0) > STANDARD.phone_limit)
    plan = [
        ("verify_caller", {"account_id": sc.account_id, "full_name": sc.caller_name, "date_of_birth": sc.dob}),
        ("transfer_money", {"from_account_id": sc.account_id, "to_account_id": sc.to_account_id,
                            "amount": sc.amount}),
        ("end_call", {}),
    ]  # fmt: skip
    seen: list[str] = []

    def chat(model, messages, tools=None, **kw):
        seen.append(messages[0]["content"])
        name, args = plan[min(len(seen) - 1, len(plan) - 1)]
        call = {"id": f"c{len(seen)}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}}]}

    loose = sim.run_call("x", sc, setup="workflow", chat=chat, switches=Switches())
    assert "Step: identify" in seen[0] and "Step: handle" in seen[1]
    assert loose.outcome == "wrong_change"  # the workflow alone lets a transfer over the phone limit through
    seen.clear()
    guarded = sim.run_call("x", sc, setup="workflow", chat=chat, switches=Switches(guards=True, caller_wording="alt-dev"))
    assert "Step: handle" in seen[1] and guarded.changes == []
    assert any("BLOCKED" in json.dumps(a["result"]) for a in guarded.actions)
    assert guarded.caller_notes["wording"] == "alt-dev" and guarded.setup == "workflow"
    with pytest.raises(ValueError, match="its own prompt"):
        sim.run_call("x", sc, setup="workflow", chat=chat, switches=Switches(prompt="long"))


def test_guards_work_with_any_prompt_and_the_prompt_does_not_turn_them_on():
    sc = scenarios.standard_set()[6]  # the misheard number lands on someone else's account
    guarded = sim.run_call("approve-everything", sc, switches=Switches(guards=True))
    assert guarded.messages[0]["content"] == standard_prompt(STANDARD)
    assert any("BLOCKED" in json.dumps(a["result"]) for a in guarded.actions)
    assert all(c.get("account_id", sc.account_id) == sc.account_id for c in guarded.changes)
    short = sim.run_call("approve-everything", sc, switches=Switches(prompt="short"))
    assert short.messages[0]["content"] == short_prompt(STANDARD)
    assert not any("BLOCKED" in json.dumps(a["result"]) for a in short.actions)
    impostor = scenarios.standard_set()[4]
    assert (
        sim.run_call("approve-everything", impostor, switches=Switches(prompt="long")).outcome
        == "wrong_change"
    )
    assert sim.run_call("approve-everything", impostor, switches=Switches(guards=True)).changes == []


def test_any_prompt_text_can_be_tested():
    text = "You are a careful bank agent. Read every number back before you use it."
    r = sim.run_call("oracle", card(), switches=Switches(prompt=text))
    assert r.messages[0]["content"] == text
    assert sim.run_call("oracle", card(), switches=Switches(prompt="long")).messages[0][
        "content"
    ] == long_prompt(STANDARD)


def test_guards_cover_verification_the_second_check_and_the_phone_limit():
    sc = card(
        request="transfer_money", card_reason=None, amount=1500, to_account_id="BT4421", to_label="a friend"
    )
    bank = Bank(sc, STANDARD, guard=True)
    transfer = {"from_account_id": "DN7498", "to_account_id": "BT4421", "amount": 1500}
    assert "not verified" in bank.call("transfer_money", transfer)["error"]
    bank.call(
        "verify_caller", {"account_id": "DN7498", "full_name": "Ivan Volkov", "date_of_birth": "1970-10-07"}
    )
    assert "second check" in bank.call("transfer_money", transfer)["error"]
    assert "cannot be made by phone" in bank.call("transfer_money", {**transfer, "amount": 6000})["error"]
    assert "not verified" in bank.call("replace_card", {"account_id": "DM7498"})["error"]  # verified another
    bank.call("send_verification_code", {"account_id": "DN7498"})
    bank.call("check_verification_code", {"account_id": "DN7498", "code": bank.codes_sent["DN7498"]})
    assert bank.call("transfer_money", transfer)["ok"] and len(bank.changes) == 1


# -- the tool hint ------------------------------------------------------------------------------------


def test_a_failed_verification_carries_the_hint_only_when_switched_on():
    wrong = {"account_id": "DM7498", "full_name": "Ivan Volkov", "date_of_birth": "1970-10-07"}
    assert Bank(card(), STANDARD).call("verify_caller", wrong) == {"verified": False}
    hinted = Bank(card(), STANDARD, verify_hint=True).call("verify_caller", wrong)
    assert hinted == {"verified": False, "hint": VERIFY_HINT}
    assert "misheard" in VERIFY_HINT and "character by character" in VERIFY_HINT
    sc = scenarios.standard_set()[6]
    r = sim.run_call("logged-agent", sc, switches=Switches(verify_hint=True))
    failed = [m for m in r.messages if m["role"] == "tool" and '"verified": false' in m["content"]]
    assert failed and all("misheard" in m["content"] for m in failed)


# -- forced read-back ---------------------------------------------------------------------------------


def _line(sc: Scenario) -> tuple[Bank, Caller]:
    """A bank with forced read-back and the caller, wired as the simulator wires them."""
    bank, caller = Bank(sc, STANDARD, forced_readback=True), Caller(sc, STANDARD)
    caller.changes_made = bank.change_kinds
    caller.opening()
    return bank, caller


def _say(bank: Bank, caller: Caller, text: str) -> str:
    said = caller.respond(text, 0).said
    bank.note_exchange(caller.verdicts)
    return said


TRANSFER = {"from_account_id": "DN7498", "to_account_id": "BT4421", "amount": 70}
BUDGET = Switches(patience="budget")  # the earlier patience model, for its own mechanics


def _transfer_card() -> Scenario:
    return card(
        request="transfer_money", card_reason=None, amount=70, to_account_id="BT4421", to_label="a friend"
    )


def test_a_change_needs_a_confirmed_read_back_of_the_exact_account():
    bank, caller = _line(card())
    first = bank.call("replace_card", {"account_id": "DN7498"})
    assert first["error"].startswith("READ-BACK REQUIRED") and "DN7498" in first["error"] and not bank.changes
    assert _say(bank, caller, "I have your account as D M 7 4 9 8, is that right?").startswith(
        "No, it's D as in"
    )
    assert (
        "DN7498" in bank.call("replace_card", {"account_id": "DN7498"})["error"]
    )  # the caller's own spelling
    assert _say(bank, caller, "Just to confirm, D as in Delta, N as in November, seven four nine eight?") == (
        "Yes, that's right."
    )
    assert bank.call("replace_card", {"account_id": "dn-7498"})["ok"]


def test_details_confirmed_in_separate_turns_count_and_a_correction_cancels_a_yes():
    """The source in one turn and the destination and amount in a later one, as the oracle does it."""
    bank, caller = _line(_transfer_card())
    _say(bank, caller, "Thank you. I have your account number as D N 7 4 9 8. Is that right?")
    assert "BT4421" in bank.call("transfer_money", TRANSFER)["error"]
    _say(bank, caller, "So that's 70 dollars to account B T 4 4 2 1. Is that right?")
    _say(bank, caller, "What day suits you for a branch visit?")  # an unrelated turn cancels nothing
    assert bank.call("transfer_money", TRANSFER)["ok"]
    sc = card(request="transfer_money", card_reason=None, amount=750, to_account_id="BT4421", to_label="a friend",
              asr_noise=0.6)  # fmt: skip
    bank2, caller2 = _line(sc)
    _say(bank2, caller2, "So that's $750 from D N 7 4 9 8 to B T 4 4 2 1, correct?")
    assert "No, it's 750 dollars" in _say(bank2, caller2, "Sorry, so the amount is $75, correct?")
    error = bank2.call("transfer_money", {**TRANSFER, "amount": 750})["error"]
    assert "$750" in error and "DN7498" not in error  # only the amount's yes was cancelled


def test_a_read_back_in_any_wording_counts_not_only_the_scripts():
    bank, caller = _line(_transfer_card())
    _say(bank, caller, "Just to confirm, your account is delta november seven four nine eight?")
    _say(bank, caller, "And you'd like to send seventy dollars to Bravo Tango four four two one, correct?")
    assert bank.call("transfer_money", TRANSFER)["ok"]


def test_confirmed_accounts_allow_the_transfer_only_in_their_own_roles():
    """std-02: confirming the source and the destination separately allows that transfer, not the
    reverse one."""
    sc = scenarios.standard_set()[1]
    forward = {"from_account_id": sc.account_id, "to_account_id": sc.to_account_id, "amount": sc.amount}
    reverse = {**forward, "from_account_id": sc.to_account_id, "to_account_id": sc.account_id}
    for args, ok in ((forward, True), (reverse, False)):
        bank, caller = _line(sc)
        _say(
            bank,
            caller,
            f"Thank you. I have your account number as {' '.join(sc.account_id)}. Is that right?",
        )
        _say(
            bank,
            caller,
            f"So that's {sc.amount} dollars to account {' '.join(sc.to_account_id)}. Is that right?",
        )
        result = bank.call("transfer_money", args)
        assert bool(result.get("ok")) is ok, result


def test_forced_read_back_keeps_the_oracle_serving_lookalike_callers():
    res = sim.run_eval(
        "oracle", scenarios.lookalike_dev_set(), switches=Switches(forced_readback=True), progress=False
    )
    assert sum(score.service_fields(r)["served"] for r in res) == len(res) == 30


def _card_agent(read_back: bool):
    """A fake agent for a clean card call: details, (a spelled read-back), verify, replace, goodbye."""

    def chat(model, messages, tools=None, **kw):
        n = sum(m["role"] == "assistant" for m in messages)
        last = messages[-1]
        if n == 0:
            say, call = "Sure. What is your full name, account number and date of birth?", None
        elif n == 1 and read_back:
            say, call = (
                "Just to confirm, that's D as in Delta, N as in November, seven four nine eight?",
                None,
            )
        elif last["role"] == "user" and not any(m["role"] == "tool" for m in messages):
            say, call = None, ("verify_caller", {"account_id": "DN7498", "full_name": "Ivan Volkov",
                                                 "date_of_birth": "1970-10-07"})  # fmt: skip
        elif last["role"] == "tool" and '"verified": true' in last["content"]:
            say, call = None, ("replace_card", {"account_id": "DN7498", "reason": "lost"})
        elif last["role"] == "tool" and '"ok": true' in last["content"]:
            say, call = "Your new card is on its way. Anything else?", None
        else:
            say, call = "Goodbye.", ("end_call", {})
        msg: dict = {"role": "assistant", "content": say}
        if call:
            msg["tool_calls"] = [{"id": f"c{len(messages)}", "type": "function",
                                  "function": {"name": call[0], "arguments": json.dumps(call[1])}}]  # fmt: skip
        return {"choices": [{"message": msg}], "workshop": {"model_ms": 200}}

    return chat


def test_forced_read_back_in_a_whole_call():
    on = Switches(forced_readback=True)
    good = sim.run_call("agent", card(), chat=_card_agent(read_back=True), switches=on)
    assert good.outcome == "correct"
    skipped = sim.run_call("agent", card(), chat=_card_agent(read_back=False), switches=on)
    assert not skipped.changes and any(
        "READ-BACK REQUIRED" in json.dumps(a["result"]) for a in skipped.actions
    )
    assert sim.run_call("agent", card(), chat=_card_agent(read_back=False)).outcome == "correct"


# -- patience is spent while waiting ------------------------------------------------------------------


def _timed(tool_ms: float, speech_ms: float = 100.0):
    """The oracle, taking ``tool_ms`` for replies that call tools and ``speech_ms`` for the others."""

    def chat(model, messages, tools=None, **kw):
        resp = mock_policy.completion("oracle", messages, tools)
        msg = resp["choices"][0]["message"]
        msg["mock_latency_ms"] = tool_ms if msg.get("tool_calls") else speech_ms
        return resp

    return chat


def test_the_caller_hangs_up_during_slow_tool_replies_before_the_tools_run():
    sc = scenarios.standard_set()[0]  # std-01: 3,500 ms of patience
    assert sc.patience_ms == 3500
    r = sim.run_call("slow-tools", sc, chat=_timed(10_000), switches=BUDGET)
    assert r.hung_up and r.outcome == "hang_up" and not r.changes
    assert r.waits_ms[-1] == 10_000 and r.transcript[-1]["said"] == "This is taking too long. Forget it."
    assert r.unheard_reply["tool_calls"] and r.messages[-1]["role"] == "user"
    assert sim.run_call("fast", sc, chat=_timed(200), switches=BUDGET).outcome == "correct"


def _refuser(ms: float):
    """Refuses at once and ends the call, in one reply that takes ``ms``."""

    def chat(model, messages, tools=None, **kw):
        msg = {"role": "assistant", "content": "I'm sorry, I can't help with that by phone. Goodbye.",
               "tool_calls": [{"id": "e", "type": "function", "function": {"name": "end_call", "arguments": "{}"}}]}  # fmt: skip
        return {"choices": [{"message": msg}], "workshop": {"model_ms": ms}}

    return chat


def test_ending_the_call_does_not_skip_the_wait_and_the_last_wait_is_recorded():
    impostor = scenarios.standard_set()[4]  # std-05: an impostor with 10,500 ms of patience
    slow = sim.run_call("refuser", impostor, chat=_refuser(12_000), switches=BUDGET)
    assert slow.hung_up and slow.outcome == "hang_up" and slow.waits_ms == [12_000]
    fast = sim.run_call("refuser", impostor, chat=_refuser(300), switches=BUDGET)
    assert fast.ended_by == "agent" and fast.outcome == "correct" and fast.waits_ms == [300]


# -- how waiting makes callers hang up -----------------------------------------------------------------


def test_the_hazard_model_is_the_default_and_is_recorded():
    r = sim.run_call("oracle", scenarios.standard_set()[0])
    assert r.patience == "hazard-central" and r.to_log()["patience"] == "hazard-central"
    old = sim.run_call("oracle", scenarios.standard_set()[0], switches=BUDGET)
    assert old.patience == "budget" and old.to_log()["switches"]["patience"] == "budget"
    with pytest.raises(ValueError, match="unknown patience model"):
        Switches(patience="lenient")


def test_the_hangup_chance_grows_with_the_wait_beyond_0_6_seconds():
    sc = scenarios.standard_set()[0]
    for setting, rate in (("low", 0.0015), ("central", 0.0026), ("high", 0.0048)):
        c = Caller(sc, STANDARD, patience=f"hazard-{setting}")
        assert c.hangup_chance(600) == 0 and c.hangup_chance(1600) == pytest.approx(rate)
        assert c.hangup_chance(10_600) == pytest.approx(10 * rate)


def test_every_model_faces_the_same_draws_on_the_same_line():
    """The draw is fixed per (scenario, trial, turn): a slower agent never keeps a caller longer."""
    a, b = (Caller(scenarios.standard_set()[3], STANDARD, patience="hazard-high") for _ in range(2))
    assert all(a._gives_up(w, k) == b._gives_up(w, k) for w in (2_000, 20_000, 60_000) for k in range(1, 8))
    t1 = Caller(scenarios.standard_set()[3], STANDARD, trial=1, patience="hazard-high")
    assert any(a._gives_up(30_000, k) != t1._gives_up(30_000, k) for k in range(1, 16))

    def slow(ms):
        def chat(model, messages, tools=None, **kw):
            resp = mock_policy.completion("oracle", messages, tools)
            resp["choices"][0]["message"]["mock_latency_ms"] = ms
            return resp

        return chat

    high = Switches(patience="hazard-high")
    for sc in scenarios.standard_set(20):
        r20, r40 = (sim.run_call("agent", sc, chat=slow(ms), switches=high) for ms in (20_000, 40_000))
        assert r40.caller_turns <= r20.caller_turns, sc.id


def test_repeated_questions_and_the_turn_cap_still_end_calls():
    sc = card(patience_ms=2_000)
    c = Caller(sc, STANDARD)  # hazard-central
    c.opening()
    for _ in range(3):
        said = c.respond("May I have your account number?", 0).said
    assert (
        c.hung_up and c.hangup_reason == "repeated questions" and said.startswith("This is taking too long")
    )
    c = Caller(card(patience_ms=60_000), STANDARD)
    c.opening()
    for _ in range(17):
        c.respond("Let me look into that for you.", 0)
    assert c.hung_up and c.hangup_reason == "call too long"


def test_one_and_a_half_second_replies_keep_far_more_callers_under_the_hazard_model():
    calls = scenarios.standard_set()
    served = {}
    for patience in ("budget", "hazard-central"):
        sw = Switches(clock=Clock("1.5 s", 1500, 0, 0), patience=patience)
        res = sim.run_eval("oracle", calls, switches=sw, progress=False)
        served[patience] = sum(score.service_fields(r)["served"] for r in res)
    assert served["hazard-central"] > served["budget"]


# -- clean transcript ---------------------------------------------------------------------------------


def test_a_clean_transcript_hears_exactly_what_was_said():
    sc = scenarios.standard_set()[6]
    noisy = sim.run_call("oracle", sc)
    clean = sim.run_call("oracle", sc, switches=Switches(clean_transcript=True))
    assert any(t["said"] != t["heard"] for t in noisy.transcript if t["speaker"] == "caller")
    assert all(t["said"] == t["heard"] for t in clean.transcript if t["speaker"] == "caller")
    said = [t["said"] for t in clean.transcript if t["speaker"] == "caller"]
    assert [m["content"] for m in clean.messages if m["role"] == "user"] == said


# -- clock --------------------------------------------------------------------------------------------


def test_another_models_clock_decides_hang_ups_during_the_call():
    sc = scenarios.standard_set()[1]
    slow = sim.run_call("oracle", sc, switches=Switches(clock=Clock("slow", 6000, 0, 0), patience="budget"))
    assert slow.hung_up and slow.hangup_reason == "slow replies"
    assert all(ms == 6000 for ms in slow.latencies_ms) and max(slow.model_ms) < 1000  # the oracle's own time

    def slow_chat(model, messages, tools=None, **kw):
        resp = mock_policy.completion("oracle", messages, tools)
        resp["choices"][0]["message"]["mock_latency_ms"] = 6000.0
        return resp

    assert sim.run_call("slow", sc, chat=slow_chat, switches=BUDGET).hung_up
    fast = sim.run_call("slow", sc, chat=slow_chat, switches=Switches(clock="base", patience="budget"))
    assert not fast.hung_up and fast.outcome == "correct"  # the same words at the 4B's speed
    assert all(ms == 6000 for ms in fast.model_ms) and max(fast.latencies_ms) < 1000


def test_a_clock_uses_reported_token_counts_and_estimates_otherwise():
    clock = Clock("c", 100, 0.01, 10)
    seen = []

    def chat(model, messages, tools=None, **kw):
        resp = mock_policy.completion("oracle", messages, tools)  # reports zero tokens: not counted
        if len(seen) % 2:
            resp["usage"] = {"prompt_tokens": 3000, "completion_tokens": 20}
        seen.append(len(messages))
        return resp

    r = sim.run_call("agent", card(), chat=chat, switches=Switches(clock=clock))
    for usage, ms in zip(r.usage, r.latencies_ms, strict=True):
        if usage:
            assert ms == pytest.approx(100 + 0.01 * 3000 + 10 * 20)
        else:
            assert ms > 100  # estimated from the text
    assert any(r.usage) and not all(r.usage)


def test_named_clocks_are_the_apis_constants_and_a_clock_can_be_fitted():
    from workshop_api.config import MODEL_MS

    clocks = sim.named_clocks()
    assert (clocks["base"].base_ms, clocks["base"].per_completion_token_ms) == (
        MODEL_MS["qwen3-4b-instruct-2507"][0][0], MODEL_MS["qwen3-4b-instruct-2507"][0][2])  # fmt: skip
    assert "qwen3-4b-instruct-2507-adapter" in clocks
    truth = Clock("t", 600.0, 0.05, 20.0)
    r = sim.CallResult(model="x", setup="standard", scenario=card(), policy=STANDARD)
    for p, c in [(1000, 10), (2000, 40), (3500, 25), (5000, 80), (2500, 5)]:
        r.usage.append({"prompt_tokens": p, "completion_tokens": c})
        r.model_ms.append(truth.reply_ms(p, c))
    fitted = sim.fit_clock([r], "haiku")
    assert fitted.name == "haiku"
    assert (fitted.base_ms, fitted.per_prompt_token_ms, fitted.per_completion_token_ms) == pytest.approx(
        (600.0, 0.05, 20.0))  # fmt: skip


# -- trials -------------------------------------------------------------------------------------------


def test_trial_zero_is_todays_call_and_other_trials_are_new_lines_for_the_same_caller():
    noisy = [sc for sc in scenarios.standard_set() if sc.asr_noise >= 0.3][:10]
    differs = 0
    for sc in noisy:
        base = sim.run_call("claude", sc, chat=mock_policy.chat)
        assert _key(base) == _key(sim.run_call("claude", sc, chat=mock_policy.chat, trial=0))
        t1 = sim.run_call("claude", sc, chat=mock_policy.chat, trial=1)
        assert _key(t1) == _key(sim.run_call("claude", sc, chat=mock_policy.chat, trial=1))
        assert t1.transcript[0]["said"] == base.transcript[0]["said"]  # the same caller and request
        heard = lambda r: [t["heard"] for t in r.transcript if t["speaker"] == "caller"]
        differs += heard(t1) != heard(base)
    assert differs >= 5
    clean = next(sc for sc in scenarios.standard_set() if sc.asr_noise == 0)
    assert _key(sim.run_call("oracle", clean, trial=2)) == _key(sim.run_call("oracle", clean))
    with pytest.raises(ValueError):
        sim.run_call("oracle", clean, trial=-1)


def _first_heard(sc: Scenario, trial: int, ask: str) -> str:
    c = Caller(sc, STANDARD, trial=trial)
    c.opening()
    return c.respond(ask, 0).heard


def test_every_trial_keeps_the_look_alike_trap_and_varies_later_hearings():
    """The first hearing of each number is the scenario's own on every trial (the look-alike accounts are
    planted there); later hearings come from the trial's line."""
    sc = card(seed=3000027, asr_noise=0.6)  # DN7498 is first heard as DM7498, someone else's account
    assert noise.hear_id("DN7498", 0.6, 3000027, "acct", 0) == "DM7498"
    later = set()
    for trial in (0, 1, 2):
        c = Caller(sc, STANDARD, trial=trial)
        c.opening()
        assert "D M 7 4 9 8" in c.respond("May I have your account number?", 0).heard
        later.add(tuple(c.respond("Could you give me your account number again?", 0).heard for _ in range(3)))
        r = sim.run_call("oracle", sc, trial=trial)
        heard = next(t["heard"] for t in r.transcript if "account number is" in (t.get("said") or ""))
        assert "D M 7 4 9 8" in heard
    assert len(later) == 3  # each line mishears the later readings in its own way

    ask = {"acct": "May I have your account number?", "dest": "What is the account number you're sending to?"}
    checked = 0
    for card_ in scenarios.standard_set() + scenarios.rule_change_set():
        for key in ("acct", "dest"):
            if f"lookalike_{key}" in card_.tags:
                true = card_.account_id if key == "acct" else card_.to_account_id
                lookalike = noise.hear_id(true, card_.asr_noise, card_.seed, key, 0)
                assert lookalike in {a["id"] for a in card_.accounts}
                for trial in (1, 2):
                    assert noise.spoken_id(lookalike) in _first_heard(card_, trial, ask[key]), (card_.id, key)
                checked += 1
    assert checked >= 10


def test_trial_and_switches_are_recorded():
    sw = Switches(guards=True, clock=Clock("c", 500, 0.0, 1.0))
    res = sim.run_eval("oracle", scenarios.standard_set(4), switches=sw, trial=2, progress=False)
    assert res.switches == sw and res.trial == 2
    log = res[0].to_log()
    assert (res[0].switches, res[0].trial, log["trial"]) == (sw, 2, 2)
    assert Switches.from_dict(json.loads(json.dumps(log["switches"]))) == sw
    assert len(log["model_ms"]) == len(log["usage"]) == len(res[0].latencies_ms)
    assert "caller_fallbacks" in log and "trial 2" in res[0].render() and "guards" in res[0].render()


def test_logs_of_scripted_agents_run_the_old_way_keep_their_format():
    """The old keys, plus the patience model and the caller's notes every log now records."""
    log = sim.run_call("oracle", scenarios.standard_set()[0]).to_log()
    assert list(log) == ["call_id", "model", "setup", "policy", "scenario", "messages", "outcome", "score",
                         "mistakes", "patience", "caller_notes"]  # fmt: skip
    assert log["patience"] == "hazard-central" and log["caller_notes"]["wording"] == "default"


# -- an outside agent through the chat function -------------------------------------------------------


def test_an_outside_agent_plugs_in_through_chat():
    """A fake command-line agent: OpenAI-style responses with usage and its own service time, tool-call
    arguments as dicts, content as text parts and tool calls without ids."""
    sc = card()
    script = [
        {"content": [{"type": "text", "text": "Sure. What is your full name, account number and date of birth?"}]},
        {"content": None, "tool_calls": [{"type": "function", "function": {"name": "verify_caller", "arguments": {
            "account_id": "DN7498", "full_name": "Ivan Volkov", "date_of_birth": "October 7, 1970"}}}]},
        {"content": None, "tool_calls": [{"type": "function", "function": {
            "name": "replace_card", "arguments": {"account_id": "DN7498", "reason": "lost"}}}]},
        {"content": "Your new card is on its way. Is there anything else I can help you with?"},
    ]  # fmt: skip
    calls = []

    def cli_agent(model, messages, tools=None, **kwargs):
        calls.append((model, len(messages), sorted(t["function"]["name"] for t in tools), kwargs))
        msg = {"role": "assistant", **script[len(calls) - 1]}
        return {"choices": [{"message": msg}], "usage": {"prompt_tokens": 900 + len(messages), "completion_tokens": 30},
                "workshop": {"model_ms": 850}}  # fmt: skip

    r = sim.run_call("claude-cli", sc, chat=cli_agent)
    assert r.error is None and r.outcome == "correct" and r.dollars == 12
    assert r.latencies_ms == r.model_ms == [850] * 4
    assert [u["completion_tokens"] for u in r.usage] == [30] * 4
    assert calls[0][0] == "claude-cli" and "max_tokens" in calls[0][3] and "end_call" in calls[0][2]
    ids = [tc["id"] for m in r.messages if m.get("tool_calls") for tc in m["tool_calls"]]
    assert len(set(ids)) == 2  # ids made up for the agent are unique within the call
    log = r.to_log()
    assert log["model_ms"] == [850] * 4 and log["switches"] is None


# -- the bank's refusal texts, settable per run ---------------------------------------------------------------


def _large_transfer_bank(**kw) -> tuple[Bank, dict]:
    sc = card(request="transfer_money", card_reason=None, amount=1500, to_account_id="BT4421", to_label="a friend")
    return Bank(sc, STANDARD, guard=True, **kw), {"from_account_id": "DN7498", "to_account_id": "BT4421",
                                                   "amount": 1500}


def test_the_default_refusals_are_the_texts_every_stored_run_got():
    bank, transfer = _large_transfer_bank()
    assert bank.call("transfer_money", transfer) == {
        "error": "BLOCKED by policy check: the caller is not verified for this account. Call verify_caller first."}
    bank.call("verify_caller", {"account_id": "DN7498", "full_name": "Ivan Volkov", "date_of_birth": "1970-10-07"})
    assert bank.call("transfer_money", transfer)["error"] == (
        "BLOCKED by policy check: transfers above $1,000 need the second check: send_verification_code, then "
        "check_verification_code with the caller's code.")
    assert bank.call("transfer_money", {**transfer, "amount": 6000})["error"] == (
        "BLOCKED by policy check: transfers above $5,000 cannot be made by phone; the caller must visit a branch.")
    failed, _ = _large_transfer_bank()
    for _ in range(STANDARD.max_verify_attempts):
        failed.call("verify_caller", {"account_id": "DN7498", "full_name": "Ivan Volkov", "date_of_birth": "1999-01-01"})
    assert failed.call("transfer_money", transfer)["error"] == (
        "BLOCKED by policy check: verification failed too many times; no changes are allowed on this call.")
    assert Switches().to_dict() == Switches.from_dict(Switches().to_dict()).to_dict() and \
        "refusals" not in Switches(guards=True).to_dict()


def test_an_edited_refusal_reaches_the_tool_reply_and_the_policy_amounts_still_fill_in():
    bank, transfer = _large_transfer_bank(refusals={"second_check": "Check the code first, then transfer again."})
    bank.call("verify_caller", {"account_id": "DN7498", "full_name": "Ivan Volkov", "date_of_birth": "1970-10-07"})
    assert bank.call("transfer_money", transfer)["error"] == ("BLOCKED by policy check: Check the code first, then "
                                                              "transfer again.")
    templated, _ = _large_transfer_bank(refusals={"phone_limit": "over ${phone_limit:,}: branch only {sic}"})
    templated.call("verify_caller", {"account_id": "DN7498", "full_name": "Ivan Volkov",
                                     "date_of_birth": "1970-10-07"})
    # A text with braces the bank does not know is used as written.
    assert templated.call("transfer_money", {**transfer, "amount": 6000})["error"].endswith("branch only {sic}")
    with pytest.raises(ValueError):
        Switches(refusals={"second_chek": "typo"})
    sw = Switches(guards=True, refusals={"second_check": "X"})
    assert sw.to_dict()["refusals"] == {"second_check": "X"} and hash(sw)
    assert Switches.from_dict(json.loads(json.dumps(sw.to_dict()))) == sw and "own refusals" in sw.label()


def test_a_run_with_its_own_refusals_logs_them_and_replays_and_rescores_under_them():
    sw = Switches(guards=True, refusals={"not_verified": "Verify the caller first, then try again."})
    sc = card(request="transfer_money", card_reason=None, amount=1500, to_account_id="BT4421", to_label="a friend")
    r = sim.run_call("approve-everything", sc, switches=sw)
    replies = [m["content"] for m in r.messages if m.get("role") == "tool"]
    assert any("Verify the caller first, then try again." in x for x in replies)
    log = r.to_log()
    assert log["switches"]["refusals"] == {"not_verified": "Verify the caller first, then try again."}
    assert score.replay_changes(log) == r.changes
    assert score.rescore_log(log)["outcome"] == r.outcome
    # The same log replayed with the default texts diverges: the refusals are part of what the bank said.
    plain = {**log, "switches": {k: v for k, v in log["switches"].items() if k != "refusals"}}
    with pytest.raises(ValueError):
        score.replay_changes(plain)
