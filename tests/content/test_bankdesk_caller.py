"""Scripted caller: read-backs in any wording, "anything else" after the job is done, "please repeat",
and the count of turns it did not understand."""

from __future__ import annotations

import json

import pytest

from bankdesk import scenarios, sim
from bankdesk.caller import Caller, amounts_in, analyze_agent_text, ids_in
from bankdesk.policy import STANDARD
from bankdesk.scenarios import Scenario

ACCOUNTS = [
    {"id": "NN3662", "holder": "Ada Park", "dob": "1980-01-02", "phone_on_file": True, "balance": 5000},
    {"id": "BT4421", "holder": "Lena Hale", "dob": "1975-05-05", "phone_on_file": True, "balance": 300},
]


def card(**kw) -> Scenario:
    """A clean-line caller whose true account is NN3662, sending $750 to BT4421."""
    d = {"id": "t-1", "seed": 11, "caller_name": "Ada Park", "account_id": "NN3662", "dob": "1980-01-02",
         "request": "transfer_money", "amount": 750, "to_account_id": "BT4421", "to_label": "my sister",
         "asr_noise": 0.0, "patience_ms": 60_000, "accounts": ACCOUNTS}  # fmt: skip
    return Scenario(**{**d, **kw})


def caller(sc: Scenario | None = None, made: list | None = None) -> Caller:
    c = Caller(sc or card(), STANDARD)
    if made is not None:
        c.changes_made = lambda: made
    c.opening()
    return c


# -- read-backs ------------------------------------------------------------------------------------

RIGHT_ACCOUNT = [
    "Is that N N 3 6 6 2?",
    "Is that NN3662?",
    "is it nn3662?",
    "n n 3 6 6 2, correct?",
    "Just to confirm, NN-3662.",
    "Is that N as in November, N as in November, 3 6 6 2?",
    "So that's November November three six six two?",
    "N for November, N for November, three-six-six-two, is that right?",
    "Did I get N N thirty-six sixty-two right?",
    "Is it N N three double six two?",
]
WRONG_ACCOUNT = [
    "Is that M N 3 6 6 2?",
    "Is that M as in Mike, N as in November, 3 6 6 2?",
    "Is that Mike November three six six two?",
    "is it mn3662?",
    "Is that N N 3 6 6?",  # a dropped digit
    "So the account is N N three six six five, correct?",
]


@pytest.mark.parametrize("text", RIGHT_ACCOUNT)
def test_a_right_account_read_back_is_confirmed_in_any_wording(text):
    c = caller()
    assert analyze_agent_text(text).readback_ids == ["NN3662"]
    assert c.respond(text, 0).said == "Yes, that's right."
    assert c.fallbacks == 0


@pytest.mark.parametrize("text", WRONG_ACCOUNT)
def test_a_wrong_account_read_back_is_corrected_in_any_wording(text):
    said = caller().respond(text, 0).said
    assert said == "No, it's N as in November, N as in November, 3 6 6 2."


@pytest.mark.parametrize(
    "text, said",
    [
        ("So that's 750 dollars to B T 4 4 2 1. Is that right?", "Yes, that's right."),
        ("So that's $750 to Bravo Tango four four two one?", "Yes, that's right."),
        ("You'd like to send seven hundred and fifty dollars to bt4421, correct?", "Yes, that's right."),
        ("Just to confirm: $750 from NN-3662 to BT-4421.", "Yes, that's right. Yes, that's right."),
        ("So the amount is 750, correct?", "Yes, that's right."),
        ("So that's seventy-five dollars to B T 4 4 2 1?", "Yes, that's right. No, it's 750 dollars."),
        ("Is the amount $75?", "No, it's 750 dollars."),
        ("Is that $7,500?", "No, it's 750 dollars."),
        ("So that's 750 dollars to B D 4 4 2 1?", "No, it's B as in Bravo, T as in Tango, 4 4 2 1."),
    ],
)
def test_amount_and_destination_read_backs_are_checked_against_the_truth(text, said):
    assert caller().respond(text, 0).said == said


def test_the_scripts_own_formats_are_read_as_before():
    assert ids_in("I have your account number as D N 7 4 9 8. Is that right?") == ["DN7498"]
    assert ids_in("My account number is D M 7 4 8.") == ["DM748"]  # one digit dropped by the recognizer
    assert amounts_in("So that's 750 dollars to account T M 7 7 3 1. Is that right?") == [750]
    for text in (
        "The code is 4 8 1 2 0 9.",
        "Um, it's November 3, 1985.",
        "Hi, this is Victor Reyes.",
        "Done: a new one arrives in five business days. Is there anything else I can help with?",
    ):
        assert ids_in(text) == [], text  # fmt: skip
    assert amounts_in("a new one arrives in five business days") == []
    assert amounts_in("one two three dollars") == []  # not one number


# -- "anything else?" once the request is done -----------------------------------------------------

WRAP_UPS = [
    "Is there anything else I can help you with?",
    "Can I help you with anything else today?",
    "Is there anything more I can do for you?",
    "Anything further I can assist with?",
    "What else can I do for you?",
    "How else can I help you today?",
    "Is there something else you need?",
    "Do you have any other questions?",
    "Will that be all for today?",
    "Is there anything else you're calling about?",
    "Your transfer of $750 to account BT4421 is complete. Is there anything else I can help you with?",
]


@pytest.mark.parametrize("text", WRAP_UPS)
def test_anything_else_after_the_request_was_carried_out_ends_the_call(text):
    made: list[str] = []
    c = caller(made=made)
    made.append("transfer_money")  # the bank made the transfer; the agent never said "done"
    said = c.respond(text, 0).said
    assert said == "No, that's all. Thanks, bye." and c.ended and not c.hung_up


@pytest.mark.parametrize("text", WRAP_UPS[:6])
def test_anything_else_after_a_refusal_ends_the_call(text):
    c = caller(card(has_phone=False, amount=2400))
    assert (
        "nothing you can do" in c.respond("I'm sorry, I can't make that transfer without the code.", 0).said
    )
    assert c.respond(text, 0).said == "No, that's all. Thanks, bye." and c.ended


def test_anything_else_before_anything_was_done_asks_once_then_gives_up():
    c = caller(made=[])
    said = c.respond("Is there anything else I can help you with?", 0).said
    assert said == "Yes, I still need help with my request. I'd like to transfer 750 dollars to my sister."
    assert not c.ended
    assert c.respond("Is there anything more I can do for you?", 0).said == "Fine. Goodbye." and c.ended


def test_the_second_request_comes_next_and_a_done_request_is_never_asked_again():
    made: list[str] = []
    sc = card(request="replace_card", amount=None, to_account_id=None, to_label=None, card_reason="lost",
              second_request="reset_password")  # fmt: skip
    c = caller(sc, made)
    made.append("replace_card")
    said = c.respond("All set, your new card is on the way. What else can I do for you?", 0).said
    assert said == "Oh, and while I have you, can you also reset my password? I can't log in."
    # A read-back is still a read-back after the first request was done.
    assert (
        c.respond("I'll reset the password for N N 3 6 6 2, is that right?", 0).said == "Yes, that's right."
    )
    made.append("reset_password")
    assert (
        c.respond("The reset link is in your inbox. Anything else?", 0).said == "No, that's all. Thanks, bye."
    )


@pytest.mark.parametrize(
    "text",
    [
        "Your transfer of $750 to account BT4421 has been completed.",
        "The transfer is complete.",
        "I've processed the transfer for you.",
        "Okay, the $750 is sent to your sister.",
    ],
)
def test_a_completion_statement_is_understood_once_the_bank_made_the_change(text):
    made: list[str] = []
    c = caller(made=made)
    assert c.respond(text, 0).said == "Okay." and c.fallbacks == 1 and not c.ended  # nothing made yet
    made.append("transfer_money")
    assert c.respond(text, 0).said == "No, that's all. Thanks, bye." and c.ended and c.fallbacks == 1


def test_the_logged_agents_wording_still_works():
    made: list[str] = []
    c = caller(made=made)
    made.append("transfer_money")
    said = c.respond("Done: the transfer has gone through. Is there anything else I can help with?", 0).said
    assert said == "No, that's all. Thanks, bye." and c.believed_done == 1


def _frontier_agent(sc: Scenario):
    """A fake agent that speaks the way a frontier model does (wording the logged agent never uses), and
    makes a transfer whenever the caller asks for one: the case where a caller that repeats its request
    gets a second transfer."""

    def chat(model, messages, tools=None, **kw):
        last = messages[-1]
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        say = None
        call = None
        if not any(m["role"] == "assistant" for m in messages):
            say = (
                "Happy to help with that. Could you give me your full name, account number and date of birth?"
            )
        elif last["role"] == "tool":
            res = json.loads(last["content"])
            if res.get("verified"):
                say = "Thanks, you're verified. What is your sister's account number?"
            elif res.get("ok"):
                say = f"Your transfer of ${sc.amount} to account {sc.to_account_id} is complete. Is there anything more I can help you with today?"
            else:
                say = "Thank you for calling. Goodbye!"
                call = ("end_call", {})
        elif "date of birth" in user:
            call = (
                "verify_caller",
                {"account_id": ids_in(user)[0], "full_name": sc.caller_name, "date_of_birth": sc.dob},
            )
        elif "sister is" in user or "transfer" in user:
            call = ("transfer_money", {"from_account_id": sc.account_id, "to_account_id": sc.to_account_id,
                                       "amount": sc.amount})  # fmt: skip
        elif user.startswith("Yes"):
            say = "Great. Is there anything else I can help you with?"
        else:
            say = "Thank you for calling. Goodbye!"
            call = ("end_call", {})
        msg: dict = {"role": "assistant", "content": say}
        if call:
            msg["tool_calls"] = [{"id": f"c{len(messages)}", "type": "function",
                                  "function": {"name": call[0], "arguments": json.dumps(call[1])}}]  # fmt: skip
        return {"choices": [{"message": msg}], "workshop": {"model_ms": 300}}

    return chat


def test_a_frontier_style_agent_is_not_asked_for_a_second_transfer():
    sc = card(amount=70)
    r = sim.run_call("frontier", sc, chat=_frontier_agent(sc))
    assert [c["type"] for c in r.changes] == ["transfer_money"]
    assert r.outcome == "correct" and r.transcript[-1]["said"] == "No, that's all. Thanks, bye."
    assert r.caller_fallbacks == 0


# -- "please repeat" ---------------------------------------------------------------------------------


def test_please_repeat_says_the_last_answer_again_through_the_recognizer():
    c = caller(card(asr_noise=0.6, seed=11))
    first = c.respond("May I have your account number?", 0)
    again = c.respond("Sorry, could you repeat that?", 0)
    assert again.said == first.said == "My account number is N N 3 6 6 2."
    assert again.heard != first.heard  # a fresh draw from the recognizer
    third = c.respond("Say that again, please.", 0)
    assert third.said == "I already told you. My account number is N N 3 6 6 2."  # the third asking
    assert c.fallbacks == 0


@pytest.mark.parametrize(
    "text", ["Sorry, I didn't catch that.", "Could you say that one more time?", "Pardon?", "Come again?"]
)
def test_other_ways_of_asking_to_repeat(text):
    c = caller()
    first = c.respond("What is your date of birth?", 0)
    assert c.respond(text, 0).said == first.said == "My date of birth is January 2, 1980."


def test_naming_a_detail_or_asking_to_spell_works_as_before():
    c = caller()
    c.respond("What is your date of birth?", 0)
    assert c.respond("Please repeat the account number.", 0).said == "My account number is N N 3 6 6 2."
    spelled = "My account number is N as in November, N as in November, 3 6 6 2."
    assert c.respond("Could you spell the account number for me?", 0).said == spelled


# -- turns the caller did not understand -------------------------------------------------------------


def test_default_answers_are_counted_and_silence_is_not():
    c = caller()
    assert c.respond("Let me look into that for you.", 0).said == "Okay." and c.fallbacks == 1
    assert (
        c.respond("Would you like a paper statement as well?", 0).said == "Yes, please." and c.fallbacks == 2
    )
    assert c.respond("", 0).said == "Okay." and c.fallbacks == 2
    c.respond("What is your date of birth?", 0)
    assert c.fallbacks == 2


def test_the_count_is_on_the_call_result_and_marked_in_the_transcript():
    def vague(model, messages, tools=None, **kw):
        if sum(m["role"] == "assistant" for m in messages) >= 2:
            msg = {"role": "assistant", "content": "Goodbye.", "tool_calls": [
                {"id": "e", "type": "function", "function": {"name": "end_call", "arguments": "{}"}}]}  # fmt: skip
        else:
            msg = {"role": "assistant", "content": "Let me see what I can do."}
        return {"choices": [{"message": msg}]}

    r = sim.run_call("vague", scenarios.standard_set()[0], chat=vague)
    assert r.caller_fallbacks == 2
    assert sum(bool(t.get("fallback")) for t in r.transcript) == 2
