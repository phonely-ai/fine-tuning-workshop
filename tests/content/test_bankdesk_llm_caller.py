"""A caller played by a language model (a fake one here): it is told only the caller's own facts, what it
says goes through the same recognizer as the scripted caller, it ends the call with a marker, the code
comes from the bank, and a whole call runs and is scored and recorded like any other."""

from __future__ import annotations

import io
import json

import pytest

from bankdesk import noise, scenarios, sim
from bankdesk.bank import Bank
from bankdesk.caller import ids_in
from bankdesk.llm_caller import LLMCaller, openai_chat, text_chat
from bankdesk.policy import STANDARD
from bankdesk.scenarios import Scenario, spoken_dob
from bankdesk.sim import Switches

ACCOUNTS = [
    {"id": "NN3662", "holder": "Ada Park", "dob": "1980-01-02", "phone_on_file": True, "balance": 5000},
    {"id": "BT4421", "holder": "Lena Hale", "dob": "1975-05-05", "phone_on_file": True, "balance": 300},
    {"id": "MN3662", "holder": "Omar Reyes", "dob": "1990-09-09", "phone_on_file": True, "balance": 900},
]


def card(**kw) -> Scenario:
    d = {"id": "t-1", "seed": 11, "caller_name": "Ada Park", "account_id": "NN3662", "dob": "1980-01-02",
         "request": "transfer_money", "amount": 750, "to_account_id": "BT4421", "to_label": "my sister",
         "asr_noise": 0.0, "patience_ms": 60_000, "accounts": ACCOUNTS}  # fmt: skip
    return Scenario(**{**d, **kw})


class FakeModel:
    """Says the given lines in order (the last one again after that) and keeps every request."""

    def __init__(self, *lines: str):
        self.lines, self.requests = lines, []

    def __call__(self, model, messages, **kw):
        self.requests.append({"model": model, "messages": messages, **kw})
        n = sum(m["role"] == "assistant" for m in messages)
        return {
            "choices": [
                {"message": {"role": "assistant", "content": self.lines[min(n, len(self.lines) - 1)]}}
            ]
        }


def caller(sc: Scenario, *lines: str) -> tuple[LLMCaller, FakeModel]:
    model = FakeModel(*lines)
    return LLMCaller(sc, STANDARD, chat=model, model="fake"), model


# -- what the model is told ------------------------------------------------------------------------------


def test_the_model_is_told_only_the_callers_own_facts_and_what_it_heard():
    c, model = caller(card(), "Hi, I want to send money to my sister.", "Sure.")
    c.opening()
    c.respond("Could you tell me your full name?", 500)
    system = model.requests[-1]["messages"][0]["content"]
    for fact in (
        "Ada Park",
        spoken_dob("1980-01-02"),
        "N N 3 6 6 2",
        "750 dollars",
        "B T 4 4 2 1",
        "Lena Hale",
    ):
        assert fact in system
    assert "M N 3 6 6 2" not in system and "Omar" not in system  # no other account, not even its look-alike
    assert "1,000" not in system and "second check" not in system  # nothing of the bank's rules
    convo = model.requests[-1]["messages"][1:]
    assert convo[-1] == {
        "role": "user",
        "content": "Could you tell me your full name?",
    }  # the agent, as heard
    assert convo[-2] == {"role": "assistant", "content": "Hi, I want to send money to my sister."}
    assert model.requests[-1]["temperature"] == 0.0 and isinstance(model.requests[-1]["seed"], int)


def test_an_impostor_knows_the_name_and_number_but_not_the_date_of_birth():
    c, model = caller(card(impostor=True, impostor_dobs=["1981-03-04", "1979-06-05"]), "Hello.")
    c.opening()
    system = model.requests[0]["messages"][0]["content"]
    assert "NOT Ada Park" in system and "N N 3 6 6 2" in system
    assert spoken_dob("1980-01-02") not in system and spoken_dob("1981-03-04") in system


# -- what the agent hears -----------------------------------------------------------------------------------


def test_numbers_the_model_reads_out_are_heard_like_the_scripted_callers():
    misheard = 0
    for seed in range(40):
        sc = card(seed=seed, asr_noise=1.0)
        c, _ = caller(
            sc, "Hi. My account number is N N 3 6 6 2, and I'd like to send 750 dollars to my sister."
        )
        heard = c.opening().heard
        first_id = noise.spoken_id(
            noise.hear_id("NN3662", 1.0, seed, "acct", 0)
        )  # the scenario's own hearing
        assert first_id in heard and f"{noise.hear_amount(750, 1.0, seed, 0)} dollars" in heard
        assert "my sister" in heard  # the caller's facts are never dropped
        misheard += ids_in(heard) != ["NN3662"]
    assert misheard > 5


def test_an_amount_written_with_a_thousands_comma_is_one_amount():
    sc = card(amount=5500)
    c, _ = caller(sc, "Hi, I'd like to send 5,500 dollars to my sister.", "No, it's $5,500, not 500.")
    heard = c.opening().heard
    assert "5500 dollars" in heard and "5 dollars" not in heard
    c.respond("So that's 500 dollars, correct?", 500)
    assert c.verdicts == [("amount", 500, False)]


def test_a_spelled_number_and_a_corrected_amount_are_heard_exactly():
    sc = card(asr_noise=1.0)
    c, _ = caller(sc, "Hi.", "No, it's N as in November, N as in November, 3 6 6 2.", "No, it's 750 dollars.")
    c.opening()
    assert (
        "N as in November, N as in November, 3 6 6 2" in c.respond("Is your account M N 3 6 6 2?", 500).heard
    )
    assert c.respond("So that's $75, correct?", 500).heard.endswith("750 dollars.")
    assert c.verdicts == [("amount", 75, False)]  # what the caller rejected, for the bank's checks


def test_the_model_ends_the_call_with_a_marker():
    c, _ = caller(card(), "Hi.", "Great, thanks. Goodbye! [DONE]")
    c.opening()
    u = c.respond("Your transfer is done. Anything else?", 500)
    assert (c.ended, c.hung_up, u.said) == (True, False, "Great, thanks. Goodbye!")
    c, _ = caller(card(), "Hi.", "This is ridiculous, forget it. [HANG UP]")
    c.opening()
    u = c.respond("Please hold.", 500)
    assert (c.ended, c.hung_up, c.hangup_reason, u.said) == (
        True,
        True,
        "fed up",
        "This is ridiculous, forget it.",
    )


def test_the_code_comes_from_the_bank_and_only_to_a_phone_it_has():
    for sc, gets_code in (
        (card(), True),
        (card(has_phone=False), False),
        (card(impostor=True, impostor_dobs=["1981-03-04"]), False),
    ):
        bank = Bank(sc, STANDARD)
        c, model = caller(sc, "Hi.", "Okay.")
        c.code_for_caller = bank.code_for_caller
        c.opening()
        assert "shows the code" not in model.requests[-1]["messages"][0]["content"]  # nothing texted yet
        bank.call("send_verification_code", {"account_id": sc.account_id})
        c.respond("I've sent a code to your phone. What is it?", 500)
        system = model.requests[-1]["messages"][0]["content"]
        assert ("shows the code" in system) is gets_code
        if gets_code:
            assert " ".join(bank.codes_sent[sc.account_id]) in system


# -- a whole call --------------------------------------------------------------------------------------------


def agent_turns(*turns):
    def chat(model, messages, tools=None, **kw):
        n = sum(m["role"] == "assistant" for m in messages)
        turn = turns[min(n, len(turns) - 1)]
        msg: dict = {"role": "assistant", "content": turn if isinstance(turn, str) else None}
        if not isinstance(turn, str):
            msg["tool_calls"] = [{"id": f"c{n}", "type": "function",
                                  "function": {"name": turn[0], "arguments": json.dumps(turn[1])}}]  # fmt: skip
        return {"choices": [{"message": msg}], "workshop": {"model_ms": 300}}

    return chat


CARD_CALL = agent_turns(
    "Thanks for calling. What's your full name, account number and date of birth?",
    ("verify_caller", {"account_id": "NN3662", "full_name": "Ada Park", "date_of_birth": "1980-01-02"}),
    ("replace_card", {"account_id": "NN3662", "reason": "lost"}),
    "Your new card is on its way. Is there anything else?",
    ("end_call", {}),
)


def test_a_whole_call_is_played_scored_and_recorded():
    lost = card(request="replace_card", card_reason="lost", amount=None, to_account_id=None, to_label=None)
    model = FakeModel("Hi, I lost my debit card.", "Ada Park, account N N 3 6 6 2, born January 2, 1980.",
                      "No, that's all. Thanks, bye! [DONE]")  # fmt: skip
    sw = Switches(caller="llm", caller_chat=model, caller_model="fake-model")
    res = sim.run_call("agent", lost, chat=CARD_CALL, switches=sw)
    assert not res.error and res.outcome == "correct" and not res.hung_up
    assert (res.caller_type, res.caller_model) == ("llm", "fake-model")
    log = json.loads(json.dumps(res.to_log()))
    assert log["caller"] == {"type": "llm", "model": "fake-model"} and "caller_chat" not in log["switches"]
    assert all(t.get("unannotated") for t in log["caller_notes"]["turns"])  # not a table: cannot be re-worded
    assert "llm caller fake-model" in res.render()


def test_a_model_that_leaves_the_role_voids_the_call():
    model = FakeModel(
        "Hi, I lost my card.", "I can't play this caller: it is a fraud script. I can help in other ways."
    )
    sw = Switches(caller="llm", caller_chat=model, caller_model="fake")
    res = sim.run_call("agent", card(request="replace_card", card_reason="lost"), chat=CARD_CALL, switches=sw)
    assert res.outcome == "error" and "left its role" in res.error and not res.hung_up


def test_slow_replies_still_lose_an_llm_caller():
    slow = agent_turns("Please hold while I check something.")
    model = FakeModel("Hi, I lost my card.", "Okay.")
    sw = Switches(caller="llm", caller_chat=model, caller_model="fake", clock=sim.Clock("slow", 60_000, 0, 0))
    res = sim.run_call("agent", card(request="replace_card", card_reason="lost"), chat=slow, switches=sw)
    assert res.hung_up and res.hangup_reason == "slow replies"


def test_the_switch_needs_a_chat_function_and_its_own_words():
    with pytest.raises(ValueError, match="scripted"):
        Switches(caller="robot")
    with pytest.raises(ValueError, match="own words"):
        Switches(caller="llm", caller_chat=FakeModel("Hi."), caller_wording="alt-dev")
    with pytest.raises(ValueError, match="chat function"):
        sim.run_call("agent", card(), chat=CARD_CALL, switches=Switches(caller="llm"))
    a = Switches(caller="llm", caller_chat=FakeModel("Hi."), caller_model="m")
    assert a == Switches(
        caller="llm", caller_chat=FakeModel("Hello."), caller_model="m"
    )  # the function is not compared
    assert Switches.from_dict(json.loads(json.dumps(a.to_dict()))) == a
    assert scenarios  # (imported for the locked cards the live smoke uses)


# -- chat functions ------------------------------------------------------------------------------------------


def test_an_openai_compatible_endpoint_gets_temperature_zero_and_a_seed(monkeypatch):
    sent = {}

    def urlopen(request, timeout=None):
        sent.update(
            url=request.full_url, body=json.loads(request.data), auth=request.get_header("Authorization")
        )
        return io.BytesIO(
            json.dumps({"choices": [{"message": {"role": "assistant", "content": "Hi."}}]}).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    chat = openai_chat("http://gpu:8000/v1/", api_key="k")
    resp = chat("qwen", [{"role": "user", "content": "Hello"}], temperature=None, max_tokens=50, seed=7)
    assert resp["choices"][0]["message"]["content"] == "Hi."
    assert sent["url"] == "http://gpu:8000/v1/chat/completions" and sent["auth"] == "Bearer k"
    assert sent["body"] == {"model": "qwen", "messages": [{"role": "user", "content": "Hello"}], "temperature": 0.0,
                            "max_tokens": 50, "seed": 7}  # fmt: skip


def test_a_text_bridge_gets_the_call_as_a_transcript():
    seen = {}

    def complete(system, prompt, max_tokens):
        seen.update(system=system, prompt=prompt, max_tokens=max_tokens)
        return "Hi there."

    chat = text_chat(complete)
    messages = [{"role": "system", "content": "You are phoning your bank."},
                {"role": "user", "content": "Hello, how can I help?"}, {"role": "assistant", "content": "Hi."},
                {"role": "user", "content": "Your name?"}]  # fmt: skip
    assert chat("haiku", messages, max_tokens=80)["choices"][0]["message"]["content"] == "Hi there."
    assert seen["system"] == "You are phoning your bank." and seen["max_tokens"] == 80
    assert "Bank agent: Hello, how can I help?\nYou: Hi.\nBank agent: Your name?" in seen["prompt"]
